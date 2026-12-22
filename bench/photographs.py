"""Compare the same fixed mesh candidates against a separate museum photograph."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image

from refbake.camera import camera_preview, fit_camera, score_masks, square_frame
from refbake.inputs import foreground, read_photo
from refbake.mesh import load_surface
from refbake.workflow import new_adapter, process

HERE = Path(__file__).resolve().parent
KEYS = ("input", "base", "naive", "refined")


def read_checked(folder, info, download):
    name = folder / info["filename"]
    if not name.is_file() and download:
        folder.mkdir(parents=True, exist_ok=True)
        with urlopen(info["image_url"], timeout=45) as response:
            data = response.read(28_000_001)
        if sha256(data).hexdigest() != info["sha256"]:
            raise ValueError(name)
        name.write_bytes(data)
    if sha256(name.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError(name)
    return name


def evaluate(pair, directory, photo):
    # The second photo is used only here. It supplies an approximate test
    # camera fitted to the *unmodified* mesh. Never refit to a candidate.
    target = read_photo(photo)
    mask, method = foreground(target)
    color, valid = square_frame(target.convert("RGB"), mask, 512)
    models = {k: load_surface(directory / (k + ".glb")) for k in KEYS}
    cam = fit_camera(models["input"], color, valid)
    row = {"pair_id": pair["pair_id"], "target_matte": method, "camera": cam.as_json()}
    pictures = [np.where(valid[..., None], color, np.array((236, 237, 235), np.uint8))]
    for name, mesh in models.items():
        view, inside = camera_preview(mesh, cam, mesh.vertices, 512)
        err = abs(view.astype(float) - color)
        row[name] = {
            "iou": score_masks(inside, valid),
            "mae_8bit": float(err[valid].mean()),
        }
        pictures.append(view)
    Image.fromarray(np.hstack(pictures)).save(directory / "comparison.jpg", quality=95)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--photos", type=Path, default=Path("museum-photos"))
    parser.add_argument("--out", type=Path, default=Path("photo-output"))
    args = parser.parse_args()
    pairs = json.loads((HERE / "pairs.json").read_text())
    info = {r["filename"]: r for r in json.loads((HERE / "sources.json").read_text())}
    adapter = new_adapter()
    reports = []
    for pair in pairs:
        dest = args.out / pair["pair_id"]
        photo = read_checked(args.photos, info[pair["input"]], args.download)
        log = process(photo, dest, provider=adapter)
        target = read_checked(args.photos, info[pair["target"]], args.download)
        row = evaluate(pair, dest, target)
        row["source_matte"] = log["matte"]
        reports.append(row)
        print(pair["pair_id"], row["input"], row["refined"], flush=True)
    result = {
        "cases": reports,
        "mean": {
            k: {
                field: float(np.mean([r[k][field] for r in reports]))
                for field in ("mae_8bit", "iou")
            }
            for k in KEYS
        },
    }
    (args.out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["mean"])


if __name__ == "__main__":
    main()
