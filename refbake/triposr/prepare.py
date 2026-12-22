"""Adapt an independently downloaded, pinned TripoSR checkout in a local cache."""

import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

TRIPOSR_REV = "107cefdc244c39106fa830359024f6a2f1c78871"
WEIGHTS = "5b521936b01fbe1890f6f9baed0254ab6351c04a"
ARTIFACTS = {
    "model.ckpt": "429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee",
    "config.yaml": "74ca708ce086bf68e97709ea6b3d91f14717921c04691e84043f0eb8fcc68e62",
    "dino.json": "b87c0270b97db085fd82cf114a761fd0f62ae7914fbd407c752a2260646b689c",
}


def verify(path, expected):
    h = sha256()
    with path.open("rb") as r:
        while chunk := r.read(1 << 20):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(path.name)


def prepare(source, models, runtime):
    rev = subprocess.check_output(
        ["git", "-C", source, "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != TRIPOSR_REV:
        raise ValueError("revision")
    for name, digest in ARTIFACTS.items():
        verify(models / name, digest)
    for path in (source / "tsr").rglob("*.py"):
        relative = path.relative_to(source)
        if path.name == "bake_texture.py":
            continue
        target = runtime / relative
        target.parent.mkdir(exist_ok=True, parents=True)
        code = subprocess.check_output(
            ["git", "-C", source, "show", TRIPOSR_REV + ":" + relative.as_posix()],
            text=True,
        )
        if path.name == "utils.py":
            code = code.replace("import rembg\n", "").replace(
                "image = rembg.remove(", "import rembg\n        image = rembg.remove("
            )
        if path.name == "isosurface.py":
            code = code.replace(
                "from torchmcubes import marching_cubes",
                'def marching_cubes(*args):\n    raise RuntimeError("Use the skimage extraction routine in the adapter")',
            )
        if path.name == "image.py":
            key = "ViTModel.config_class.from_pretrained("
            left = code.index(key)
            right = code.index("\n        )", left)
            code = (
                code[:left]
                + "ViTModel.config_class.from_json_file(str(__import__('pathlib').Path(__file__).parents[3] / 'dino.json'))"
                + code[right:]
            )
        if path.name == "system.py":
            code = code.replace(
                'torch.load(weight_path, map_location="cpu")',
                'torch.load(weight_path, map_location="cpu", weights_only=True)',
            )
        target.write_text(code)
    shutil.copyfile(source / "LICENSE", runtime / "LICENSE")
    shutil.copyfile(models / "dino.json", runtime / "dino.json")


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))


def install(weights, vision):
    import platform
    import urllib.request
    from tempfile import TemporaryDirectory

    from ..inputs import CACHE

    tools = CACHE / ".tools"
    tools.mkdir(exist_ok=True, parents=True)
    if vision:
        if platform.system() != "Darwin":
            raise RuntimeError("macOS 14+")
        subprocess.run(
            [
                "swiftc",
                "-O",
                Path(__file__).with_name("Foreground.swift"),
                "-o",
                tools / "foreground",
            ],
            check=True,
        )
    if not weights:
        return
    folder = CACHE / "models" / "TripoSR"
    folder.mkdir(exist_ok=True, parents=True)
    for name, digest in ARTIFACTS.items():
        final = folder / name
        if final.exists():
            verify(final, digest)
            continue
        url = (
            "https://huggingface.co/facebook/dino-vitb16/resolve/main/config.json"
            if name == "dino.json"
            else "https://huggingface.co/stabilityai/TripoSR/resolve/"
            + WEIGHTS
            + "/"
            + name
        )
        tmp = folder / (name + ".part")
        print(name, flush=True)
        with (
            urllib.request.urlopen(url, timeout=240) as response,
            tmp.open("wb") as out,
        ):
            shutil.copyfileobj(response, out, 2**20)
        verify(tmp, digest)
        tmp.replace(final)
    with TemporaryDirectory() as td:
        repo = Path(td)
        subprocess.run(["git", "init", "-q", repo], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                repo,
                "fetch",
                "--quiet",
                "--depth=1",
                "https://github.com/VAST-AI-Research/TripoSR.git",
                TRIPOSR_REV,
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", repo, "checkout", "--quiet", "--detach", "FETCH_HEAD"],
            check=True,
        )
        prepare(repo, folder, tools / "runtime")
