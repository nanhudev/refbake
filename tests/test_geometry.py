import numpy as np
import pytest

from refbake.camera import Camera, score_masks
from refbake.geometry import (
    candidates,
    crossing,
    filter_shells,
    limit_motion,
    triangles,
)
from refbake.mesh import safe_normals
from refbake.raster import interp, raster, sample


@pytest.mark.parametrize("perspective", [0, 0.34, 0.7])
def test_lift_preserves_camera_depth(perspective):
    rng = np.random.default_rng(19)
    camera = Camera(
        np.zeros(3, np.float32),
        1.3,
        np.eye(3, dtype=np.float32),
        0.81,
        np.array([0.45, 0.48], np.float32),
        perspective,
        (0, 0, 0),
    )
    xyz = rng.uniform(-0.43, 0.43, size=(37, 3)).astype(np.float32)
    film = camera.project(xyz, 521)
    np.testing.assert_allclose(camera.at_depth(xyz, film[:, :2], 521), xyz, atol=2e-7)
    edited = camera.at_depth(xyz, film[:, :2] + 6.0, 521)
    np.testing.assert_allclose(camera.local(edited)[:, 2], film[:, 2], atol=1e-7)
    np.testing.assert_allclose(
        camera.project(edited, 521)[:, :2], film[:, :2] + 6.0, atol=0.0001
    )


def test_raster_nearest_fragment_and_barycentrics():
    v = np.array(
        [[1, 1, 0], [9, 1, 0], [1, 9, 0], [1, 1, 1], [9, 1, 1], [1, 9, 1]], np.float32
    )
    f = np.arange(6).reshape(2, 3)
    for batch in (9, 14000):
        frag = raster(v, f, 11, 11, batch=batch)
        assert frag.face[3, 3] == 1 and frag.depth[3, 3] == 1 and not frag.keep[7, 8]
        np.testing.assert_allclose(frag.weights[3, 3], [0.25, 0.25])
        idx = frag.keep
        pts = interp(v, f, frag.face[idx], frag.weights[idx])
        np.testing.assert_allclose(pts[:, :2], np.column_stack(np.where(idx))[:, ::-1])
        assert score_masks(idx, idx) == 1


def test_bilinear_border():
    a = np.arange(9, dtype=np.float32).reshape(3, 3)
    np.testing.assert_allclose(
        sample(a, np.array([[-0.5, 1], [0.5, 0.5], [9, 9]])), [3, 2, 8]
    )


def test_non_intersection_backtracking():
    points = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0.1, 0.5, 0.1],
            [0.6, 0.2, 0.1],
            [0.3, 0.2, 0.2],
        ],
        np.float32,
    )
    f = np.array([[0, 1, 2], [3, 4, 5]])
    moved = points.copy()
    moved[4, 2] = -0.2
    potential = candidates(moved, f)
    assert len(potential) == 1
    assert crossing(moved, f, potential).all()
    assert not crossing(points, f, potential).any()
    stable, info = limit_motion(points, moved, f)
    assert not crossing(stable, f, potential).any()
    assert info["collision_steps"] > 0 and not info["fallback"]


def test_candidate_pairs_are_conservative():
    rng = np.random.default_rng(55)
    points = rng.normal(size=(111, 3)).astype(np.float32)
    f = np.arange(111).reshape(-1, 3)
    t = points[f]
    a, b = t.min(1), t.max(1)
    expected = {
        (i, j)
        for i in range(len(f))
        for j in range(i + 1, len(f))
        if (a[i] <= b[j]).all() and (a[j] <= b[i]).all()
    }
    result = {tuple(sorted(p)) for p in candidates(points, f)}
    assert result == expected


def test_fold_guard_and_welded_seam():
    points = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]], np.float32
    )
    f = np.array([[0, 1, 2], [3, 4, 5]])
    target = points.copy()
    target[1, 0] = -0.5
    corrected, info = limit_motion(points, target, f)
    np.testing.assert_array_equal(corrected[1], corrected[4])
    assert np.all(np.sum(triangles(points, f) * triangles(corrected, f), axis=1) > 0)
    assert info["limited_vertices"] > 0 and not info["fallback"]


def test_opposite_sheet_is_not_a_volume():
    p = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 1], [2, 0, 0], [2, 1, 1]],
        np.float32,
    )
    f = np.array([[0, 1, 2], [1, 2, 3], [0, 1, 3], [0, 2, 3], [4, 5, 6], [5, 4, 6]])
    clean, faces = filter_shells(p, f)
    assert len(clean) == len(faces) == 4
    np.testing.assert_allclose(
        np.linalg.norm(safe_normals(np.zeros_like(p), p, f), axis=1), 1, atol=1e-6
    )
