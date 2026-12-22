"""Input-independent reconstruction, refinement, and result inspection."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .bake import bake
from .camera import camera_preview, fit_camera, score_masks, square_frame
from .fit import refine
from .inputs import CACHE, foreground, read_photo
from .mesh import load_surface, targets, write_glb


@dataclass(frozen=True)
class Options:
    size: int = 1024
    shape: float = 1.0
    detail: float = 1.0
    view: str = "auto"
    mask: str = "auto"
    resolution: int = 144
    faces: int = 18000
    compare: bool = True
    angles: tuple | None = None

    def check(self):
        if self.size not in {512, 768, 1024, 1536, 2048}:
            raise ValueError("size")
        if not 0 <= self.shape <= 1.0 or not 0 <= self.detail <= 1.0:
            raise ValueError("strength")
        if self.view not in ["auto", "front"] or self.mask not in [
            "auto",
            "border",
            "full",
        ]:
            raise ValueError("options")
        if not 64 <= self.resolution <= 256 or not 2000 <= self.faces <= 150000:
            raise ValueError("budget")
        if self.angles is not None and (
            len(self.angles) != 4
            or not all(np.isfinite(self.angles))
            or not 0 <= self.angles[3] <= 0.7
        ):
            raise ValueError("angles")


def adapter_ready():
    return all(
        (CACHE / name).is_file()
        for name in [
            "models/TripoSR/model.ckpt",
            "models/TripoSR/config.yaml",
            ".tools/runtime/tsr/system.py",
            ".tools/runtime/dino.json",
        ]
    )


def new_adapter():
    if not adapter_ready():
        raise ValueError("missing_adapter")
    from .triposr.reconstruction import Triplane

    return Triplane(CACHE / "models/TripoSR", CACHE / ".tools/runtime")


def save_photo(rgb, mask, out):
    preview = Image.fromarray(rgb)
    preview.putalpha(Image.fromarray(np.uint8(mask) * 255))
    preview.thumbnail((940, 940), Image.Resampling.LANCZOS)
    preview.save(out / "reference.png")


def process(
    photo, out, *, glb=None, mask=None, options=None, provider=None, progress=None
):
    opts = options or Options()
    opts.check()
    t0 = time.perf_counter()
    stamps = {}

    def step(stage):
        stamps[stage] = time.perf_counter() - t0
        if progress:
            progress(stage)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    step("reading")
    source = read_photo(photo)
    step("segmentation")
    alpha, which = foreground(source, opts.mask, mask)
    rgb, visible = square_frame(
        source.convert("RGB"), alpha, min(max(1024, opts.size), 1800)
    )
    save_photo(rgb, visible, out)
    if glb is None:
        step("infer")
        if provider is None:
            provider = new_adapter()
        from .triposr.reconstruction import prep

        supplied = provider.generate(
            prep(source, alpha), res=opts.resolution, max_faces=opts.faces
        ).export(file_type="glb", tree_postprocessor=targets)
        initial = "TripoSR"
    else:
        supplied = glb if isinstance(glb, bytes) else Path(glb).read_bytes()
        initial = "supplied"
    step("matching")
    mesh = load_surface(supplied)
    cam = fit_camera(
        mesh,
        rgb,
        visible,
        expected_front=glb is None or opts.view == "front",
        angles=opts.angles,
    )
    step("fit")
    vertices, report = refine(mesh, cam, visible, opts.shape)
    result = bake(
        mesh,
        cam,
        vertices,
        rgb,
        visible,
        opts.size,
        comparisons=opts.compare,
        detail=opts.detail,
        progress=step,
    )
    step("packing")
    files = {}

    def write(name, v, normals, tex):
        content = write_glb(mesh, v, normals, result.layout, tex, "RefBake")
        (out / (name + ".glb")).write_bytes(content)
        files[name] = len(content)

    write("refined", vertices, result.normals, result.image)
    if opts.compare:
        write("naive", vertices, result.normals, result.baseline)
        write("coverage", vertices, result.normals, result.heatmap)
        write("base", mesh.vertices, mesh.normals, result.original)
        (out / "input.glb").write_bytes(supplied)
        files["input"] = len(supplied)
    step("verify")
    assembled = load_surface(out / "refined.glb")
    if len(assembled.faces) != len(mesh.faces) or not assembled.images:
        raise ValueError("invalid_export")
    metric_size = 512
    sample = (
        cv2.resize(
            visible.astype(np.uint8),
            (metric_size, metric_size),
            interpolation=cv2.INTER_NEAREST_EXACT,
        )
        > 0
    )
    ref = cv2.resize(rgb, (metric_size, metric_size), interpolation=cv2.INTER_AREA)
    metrics = {"size": metric_size}
    for key, model in [("input", mesh), ("refined", assembled)]:
        shot, inside = camera_preview(model, cam, model.vertices, metric_size)
        err = np.abs(shot.astype(np.int16) - ref.astype(np.int16))[sample]
        metrics[key] = {
            "source_iou": score_masks(inside, sample),
            "source_mae_8bit": float(err.mean()),
        }
        if opts.compare:
            Image.fromarray(shot).save(out / (key + ".jpg"), quality=95)
    elapsed = time.perf_counter() - t0
    _, _, bw, bh = cv2.boundingRect(visible.astype(np.uint8))
    report = {
        "frame": [bw, bh],
        "format": "refbake/1",
        "provider": initial,
        "matte": which,
        "camera": cam.as_json(),
        "fit": report,
        "bake": result.stats,
        "reference_view": metrics,
        "triangles": len(mesh.faces),
        "bytes": files,
        "elapsed_s": round(elapsed, 3),
        "options": vars(opts),
        "stage_start_s": {k: round(v, 3) for k, v in stamps.items()},
    }
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    return report
