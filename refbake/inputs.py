"""Input bounds, alpha handling and provider-neutral object selection."""

import io
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

CACHE = Path(
    os.environ.get("REFBAKE_HOME", Path.home() / ".cache" / "refbake")
).expanduser()
MAX_PIXELS = 32_000_000
MAX_EDGE = 2600


def read_photo(data):
    if isinstance(data, (str, Path)):
        data = Path(data).read_bytes()
    if len(data) > 28_000_000:
        raise ValueError("image_limit")
    try:
        if data[4:8] == b"ftyp":
            try:
                import pillow_heif

                pillow_heif.register_heif_opener()
            except ImportError:
                pass
        image = Image.open(
            io.BytesIO(data),
            formats=[
                n
                for n in ("PNG", "JPEG", "WEBP", "HEIF")
                if n != "HEIF" or "HEIF" in Image.OPEN
            ],
        )
        if image.width * image.height > MAX_PIXELS or min(image.size) < 32:
            raise ValueError("image_limit")
        image = ImageOps.exif_transpose(image)
        image.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
        image = image.convert("RGBA")
        image.info.clear()
        return image
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("invalid_image") from exc


def native_alpha(image):
    helper = CACHE / ".tools" / "foreground"
    if not helper.is_file():
        return None
    with tempfile.TemporaryDirectory(prefix="refbake-") as d:
        src, mask = Path(d) / "in.png", Path(d) / "mask.png"
        image.convert("RGB").save(src)
        try:
            p = subprocess.run(
                [str(helper), str(src), str(mask)],
                timeout=25,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if p.returncode or not mask.is_file():
                return None
            with Image.open(mask) as a:
                return a.convert("L")
        except (OSError, subprocess.TimeoutExpired):
            return None


def contrast_alpha(image):
    """Classical border-based segmentation for studio photographs."""
    w, h = image.size
    s = min(1.0, 800.0 / max(w, h))
    rgb = np.asarray(image.convert("RGB").resize((round(w * s), round(h * s))))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    a, b = lab.shape[:2]
    l = np.median(lab[:, :4, :], axis=1)
    r = np.median(lab[:, -4:, :], axis=1)
    top = np.median(lab[:4], axis=0)
    bottom = np.median(lab[-4:], axis=0)
    fy = np.linspace(0, 1, a, dtype=np.float32)[:, None, None]
    fx = np.linspace(0, 1, b, dtype=np.float32)[None, :, None]
    lr = l[:, None, :] * (1 - fx) + r[:, None, :] * fx
    tb = top[None, :, :] * (1 - fy) + bottom[None, :, :] * fy
    dist = np.minimum(
        np.linalg.norm(lab - lr, axis=2), np.linalg.norm(lab - tb, axis=2)
    )
    dist = cv2.GaussianBlur(dist, (0, 0), 1.0)
    step = float(np.clip(np.percentile(dist, 88) * 0.19, 9, 31))
    fg = (dist > step).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    num, labels, stats, cent = cv2.connectedComponentsWithStats(fg)
    if num < 2:
        raise ValueError("empty_matte")
    weight = stats[:, 4] * np.exp(-5 * (((cent - (b / 2, a / 2)) / [b, a]) ** 2).sum(1))
    k = 1 + np.argmax(weight[1:])
    keep = (labels == k).astype(np.uint8)
    if keep.mean() < 0.009:
        raise ValueError("empty_matte")
    cnt, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(keep, cnt, -1, 1, -1)
    return Image.fromarray(keep * 255).resize((w, h), Image.Resampling.LANCZOS)


def foreground(image, mode="auto", mask=None):
    if mask is not None:
        m = read_photo(mask).convert("L").resize(image.size, Image.Resampling.BILINEAR)
        method = "explicit"
    elif mode == "full":
        m = Image.new("L", image.size, 255)
        method = "full"
    elif image.getchannel("A").getextrema()[0] < 50:
        m = image.getchannel("A")
        method = "alpha"
    else:
        m = native_alpha(image) if mode == "auto" else None
        method = "vision"
        if m is None:
            method = "border"
            m = contrast_alpha(image)
    if not m.getbbox():
        raise ValueError("empty_matte")
    return m, method
