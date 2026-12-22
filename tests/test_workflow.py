import io
import json
import struct
import time

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from refbake.camera import Camera, camera_preview
from refbake.inputs import foreground, read_photo
from refbake.mesh import check_container, load_surface
from refbake.serve import studio
from refbake.workflow import Options, process


def photograph():
    image = Image.new("RGBA", (220, 220))
    d = ImageDraw.Draw(image)
    d.rectangle((20, 20, 199, 199), fill=(229, 50, 21, 255))
    d.rectangle((114, 30, 140, 162), fill=(248, 209, 10, 255))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def solid():
    obj = trimesh.creation.box(extents=(1, 1, 0.33))
    obj.visual.vertex_colors = [7, 28, 117, 255]
    return obj.export(file_type="glb")


def test_photo_and_alpha():
    photo = read_photo(photograph())
    mask, method = foreground(photo)
    assert mask.getbbox() == (20, 20, 200, 200) and method == "alpha"
    assert foreground(photo, "full")[0].getbbox() == (0, 0, 220, 220)
    with pytest.raises(ValueError, match="invalid_image"):
        read_photo(b"invalid")
    arg = Image.new("RGBA", (220, 220), "white")
    ImageDraw.Draw(arg).ellipse((50, 25, 170, 200), fill="navy")
    m, method = foreground(arg, "border")
    assert (
        method == "border" and m.getpixel((110, 90)) == 255 and m.getpixel((0, 0)) == 0
    )


def test_geometry_unchanged_and_reverse_protected(tmp_path):
    raw = solid()
    options = Options(size=512, shape=0, view="front", angles=(0, 0, 0, 0))
    progress = []
    log = process(
        photograph(), tmp_path, glb=raw, options=options, progress=progress.append
    )
    assert log["fit"]["max_displacement_fraction"] == 0
    assert log["provider"] == "supplied" and "infer" not in progress
    assert (tmp_path / "input.glb").read_bytes() == raw
    assert json.loads((tmp_path / "report.json").read_text())["triangles"] == 12
    results = {
        k: load_surface(tmp_path / (k + ".glb"))
        for k in ("input", "base", "refined", "naive", "coverage")
    }
    src = results["input"]
    for result in results.values():
        np.testing.assert_allclose(
            result.vertices[result.faces], src.vertices[src.faces], atol=1e-7
        )

    def rgb(key, back=False):
        rot = np.diag([-1, 1, -1] if back else [1, 1, 1]).astype(np.float32)
        cam = Camera(
            np.zeros(3, np.float32), 1, rot, 0.85, np.array([0.5, 0.5]), 0, (0, 0, 0)
        )
        mesh = results[key]
        pic, _ = camera_preview(mesh, cam, mesh.vertices, 128)
        return pic[46:81, 46:81].astype(float).mean((0, 1))

    assert rgb("coverage").min() > 235
    assert rgb("coverage", True).max() < 1
    assert rgb("naive", True)[0] > 180
    assert rgb("refined")[0] > 180
    np.testing.assert_allclose(rgb("refined", True), rgb("input", True), atol=2)
    assert (
        log["reference_view"]["refined"]["source_mae_8bit"]
        < log["reference_view"]["input"]["source_mae_8bit"] * 0.2
    )


def test_cli_rejects_nonempty_output(tmp_path, monkeypatch):
    import sys

    from refbake.__main__ import main

    marker = tmp_path / "refined.glb"
    marker.write_bytes(b"keep")
    monkeypatch.setattr(
        sys, "argv", ["refbake", "build", "sample.png", "-o", str(tmp_path)]
    )
    with pytest.raises(SystemExit):
        main()
    assert marker.read_bytes() == b"keep"


@pytest.mark.parametrize(
    "changes,code",
    [
        ({"buffers": [{"uri": "outside.bin"}]}, "external_resources"),
        ({"images": [{"uri": "outside.png"}]}, "external_resources"),
        ({"nodes": [{"children": [0]}]}, "invalid_glb"),
        ({"animations": [{}]}, "static_mesh_only"),
        ({"skins": [{}]}, "static_mesh_only"),
        ({"meshes": [{"primitives": [{"mode": 0}]}]}, "static_mesh_only"),
    ],
)
def test_static_input_policy(changes, code):
    header = json.dumps({"buffers": [{}], **changes}).encode()
    raw = (
        struct.pack("<4sIII4s", b"glTF", 2, 20 + len(header), len(header), b"JSON")
        + header
    )
    with pytest.raises(ValueError, match=code):
        check_container(raw)


def test_temporary_loopback_processing():
    origin = "http://127.0.0.1:7861"
    request_headers = {"X-RefBake": "1", "Origin": origin}
    with TestClient(studio(), base_url=origin) as client:
        assert client.get("/api/config").json()["name"] == "RefBake"
        assert (
            client.get("/api/config", headers={"host": "other.example"}).status_code
            == 403
        )
        assert (
            client.post(
                "/api/jobs", headers={"Origin": "https://other.example"}
            ).status_code
            == 403
        )
        assert client.post("/api/jobs").status_code == 403
        response = client.post(
            "/api/jobs",
            files={"photo": ("input.png", photograph()), "model": ("raw.glb", solid())},
            data={"size": 512, "keep": "true", "view": "front"},
            headers=request_headers,
        )
        assert response.status_code == 200
        url = "/api/jobs/" + response.json()["id"]
        for _ in range(300):
            job = client.get(url).json()
            if job["stage"] in ("finished", "error"):
                break
            time.sleep(0.025)
        assert job["stage"] == "finished", job
        res = client.get(url + "/refined.glb")
        assert res.headers["cache-control"] == "no-store"
        assert len(load_surface(res.content).faces) == 12
        assert client.get(url + "/unlisted.txt").status_code == 404
        assert client.get("/").status_code == 200
        path = client.app.state.runtime.directory.name
    from pathlib import Path

    assert not Path(path).exists()
