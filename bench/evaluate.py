"""Evaluate fixed-camera, held-out renders of known textured solids.

Only the +Z image and the perturbed mesh enter the refinement call.
The evaluation cameras are fixed in world coordinates across every method.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from make_pairs import build
from PIL import Image
from scipy.spatial.transform import Rotation
from shapes import CASES

from refbake.camera import Camera, camera_preview, score_masks
from refbake.mesh import load_surface
from refbake.workflow import Options, process

ANGLES = (0, -30, 30, -60, 60, -120, 120, 180)
METHODS = ("input", "base", "naive", "refined")
GROUPS = {
    "source": (0,),
    "oblique": (-30, 30, -60, 60),
    "reverse": (-120, 120, 180),
    "back": (180,),
    "held_out": ANGLES[1:],
}


def camera(truth, angle):
    yaw = Rotation.from_euler("y", -angle, degrees=True).as_matrix().astype(np.float32)
    # A single bounding sphere defines the crop shared across yaw and variant.
    unit = float(np.linalg.norm(truth.vertices, axis=1).max() * 2.0)
    return Camera(
        np.zeros(3, np.float32),
        unit,
        yaw,
        0.95,
        np.array([0.5, 0.5], np.float32),
        0.0,
        (angle, 0, 0),
    )


def render(model, cam, size=512):
    rgb, mask = camera_preview(model, cam, model.vertices, size)
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        raise ValueError("clipped")
    return rgb, mask


def measure(truth, candidate):
    ref, visible = truth
    pred, inside = candidate
    mae = np.abs(ref.astype(np.float32) - pred)[visible].mean()
    return {"mae_8bit": float(mae), "iou": score_masks(inside, visible)}


def run_case(key, dest, save_images):
    case, data = build(key)
    dest.mkdir(exist_ok=True, parents=True)
    truth = load_surface(data["truth"])
    rgb, mask = render(truth, camera(truth, 0), 1024)
    image = Image.fromarray(rgb)
    image.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    source = dest / "photo.png"
    image.save(source)
    result = process(
        source,
        dest,
        glb=data["rough"],
        options=Options(size=768, view="front", compare=True),
    )
    variants = {k: load_surface(dest / (k + ".glb")) for k in METHODS}
    rows = []
    for angle in ANGLES:
        cam = camera(truth, angle)
        ideal = render(truth, cam)
        row = {"yaw": angle}
        shot = [ideal[0]]
        for k, mesh in variants.items():
            prediction = render(mesh, cam)
            row[k] = measure(ideal, prediction)
            shot.append(prediction[0])
        rows.append(row)
        if save_images:
            Image.fromarray(np.hstack(shot)).save(dest / f"{angle:+04d}.png")
    return {
        "id": key,
        "triangles": case["triangles"],
        "estimated_pose": result["camera"]["angles"],
        "estimated_perspective": result["camera"]["perspective"],
        "scores": rows,
    }


def summary(cases):
    rows = [r for c in cases for r in c["scores"]]
    return {
        group: {
            k: {
                metric: round(
                    float(np.mean([r[k][metric] for r in rows if r["yaw"] in angles])),
                    6,
                )
                for metric in ("mae_8bit", "iou")
            }
            for k in METHODS
        }
        for group, angles in GROUPS.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-output"))
    parser.add_argument("--images", action="store_true")
    args = parser.parse_args()
    cases = []
    for key in CASES:
        report = run_case(key, args.out / key, args.images)
        cases.append(report)
        print(key, report["estimated_pose"], summary([report])["held_out"], flush=True)
    results = {
        "schema": "fixed-yaw/1",
        "side": 512,
        "bake_size": 768,
        "yaw": ANGLES,
        "groups": GROUPS,
        "mean": summary(cases),
        "cases": cases,
    }
    (args.out / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(results["mean"], indent=2))


if __name__ == "__main__":
    main()
