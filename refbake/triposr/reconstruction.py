"""Optional implicit shape provider. It never chooses or overrides a procedural fit."""

import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch
import trimesh
from PIL import Image, ImageOps
from skimage.measure import marching_cubes


def prep(img, matte=None, fill=0.85):
    rgba = ImageOps.exif_transpose(img).convert("RGBA")
    if matte is not None:
        rgba.putalpha(matte.convert("L").resize(rgba.size))
    box = rgba.getchannel("A").point(lambda p: 255 if p >= 18 else 0).getbbox()
    if not box:
        raise ValueError("no silhouette")
    rgba = rgba.crop(box)
    size = int(np.ceil(max(rgba.size) / fill))
    out = Image.new("RGB", (size, size), (127, 127, 127))
    out.paste(
        rgba,
        ((size - rgba.width) // 2, (size - rgba.height) // 2),
        rgba.getchannel("A"),
    )
    return out


class Triplane:
    def __init__(self, root, runtime, device="auto"):
        sys.path.insert(0, str(runtime.resolve()))
        from tsr.system import TSR

        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        self.device = device
        self.model = (
            TSR.from_pretrained(str(root), "config.yaml", "model.ckpt")
            .eval()
            .to(device)
        )
        self.model.renderer.set_chunk_size(65536)
        self.radius = self.model.renderer.cfg.radius

    @torch.inference_mode()
    def generate(self, image, res=128, notify=None, threshold=25, max_faces=18000):
        def tick(stage):
            if notify:
                notify(stage)

        m, dev = self.model, self.device
        tick("encoding")
        plane = m([image], device=dev)[0]
        if dev == "mps":
            torch.mps.synchronize()
        tick("sampling")

        def query(points, key):
            return (
                m.renderer.query_triplane(m.decoder, points, plane)[key].cpu().numpy()
            )

        lin = torch.linspace(-self.radius, self.radius, res, device=dev)
        field = np.empty((res, res, res), np.float32)
        step = max(1, 262144 // (res * res))
        for i in range(0, res, step):
            grid = torch.stack(
                torch.meshgrid(lin[i : i + step], lin, lin, indexing="ij"), dim=-1
            ).reshape(-1, 3)
            field[i : i + step] = query(grid, "density_act").reshape(-1, res, res)
        tick("surface")
        xyz, faces, _, _ = marching_cubes(
            field, level=threshold, allow_degenerate=False, gradient_direction="ascent"
        )
        xyz = xyz / (res - 1) * 2 * self.radius - self.radius
        if len(faces) > max_faces:
            import fast_simplification

            xyz, faces = fast_simplification.simplify(
                xyz.astype(np.float64), faces.astype(np.int32), target_count=max_faces
            )
            xyz = xyz.astype(np.float32)
        from ..geometry import filter_shells

        xyz, faces = filter_shells(xyz, faces)
        colors = query(torch.from_numpy(np.ascontiguousarray(xyz)).to(dev), "color")
        # glTF stores COLOR_0 in linear space; the radiance decoder predicts display RGB.
        colors = np.where(
            colors <= 0.04045, colors / 12.92, ((colors + 0.055) / 1.055) ** 2.4
        )
        mesh = trimesh.Trimesh(
            vertices=xyz[:, [1, 2, 0]],
            faces=faces.copy(),
            vertex_colors=(np.clip(colors, 0, 1) * 255 + 0.5).astype("uint8"),
            process=False,
        )
        if mesh.volume < 0:
            mesh.invert()
        return mesh
