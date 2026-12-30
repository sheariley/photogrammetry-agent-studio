import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fitting
import shapes
import studio

TRUE = {"height": 40.0, "width": 60.0, "top_width": 30.0}
START = {"height": 45.0, "width": 55.0, "top_width": 35.0}
PLACE = {"x": 12.0, "y": -7.0, "yaw_deg": 10.0}


def hex_frustum(d):
    return shapes.stack([(0, shapes.regular_polygon(6, d["width"])),
                         (d["height"], shapes.regular_polygon(6, d["top_width"]))])


def sample(keep, count=20000):
    """Noisy surface points where keep(points) is true, plus 5% clutter."""
    rng = np.random.default_rng(1)
    hull = trimesh.convex.convex_hull(fitting.to_table(np.vstack(hex_frustum(TRUE)), PLACE))
    points = trimesh.sample.sample_surface(hull, count, seed=1)[0]
    points = points[(points[:, 2] > 1) & keep(points)]
    points = points + rng.normal(0, 0.1, points.shape)
    clutter = rng.uniform([-30, -50, 1], [55, 35, 45], (len(points) // 20, 3))
    return np.vstack([points, clutter])


def cameras():
    out = {}
    for i, a in enumerate(np.radians([10, 80, 200])):
        eye = np.array([300 * np.cos(a), 300 * np.sin(a), 90.0])
        z = -eye / np.linalg.norm(eye)
        x = np.cross([0, 0, -1.0], z)
        x /= np.linalg.norm(x)
        R = np.array([x, np.cross(z, x), z])
        pose = (R, -R @ eye, (3000.0, 2000.0, 1126.0, 0.02))
        out[f"{i}.jpg"] = (eye, lambda X, pose=pose: studio.project_point(X, pose))
    return out


def all_marks(views):
    return {n: np.unique([project(c) for c in fitting.visible_corners(hex_frustum(TRUE), PLACE, eye)],
                         axis=0).tolist() for n, (eye, project) in views.items()}


def test_stack_builds_expected_solid():
    s = shapes.solid(shapes.stack([(0, shapes.rectangle(10, 20)), (30, shapes.rectangle(10, 20))]))
    assert s.isValid() and s.Volume() == pytest.approx(6000)
    pyramid = shapes.solid(shapes.stack([(0, shapes.rectangle(10, 10))], apex_z=30))
    assert pyramid.isValid() and pyramid.Volume() == pytest.approx(1000)


def test_raise_face_adds_pyramid():
    box = shapes.stack([(0, shapes.rectangle(10, 10)), (10, shapes.rectangle(10, 10))])
    s = shapes.solid(box[:-1] + shapes.raise_face(box[-1], [0, 0, 13]))
    assert s.isValid() and len(s.Faces()) == 9 and s.Volume() == pytest.approx(1100)


def test_cut_corner_square_dimensions():
    corners = shapes.cut_corner_square(76.5, 90.6)
    assert np.ptp(corners[:, 0]) == pytest.approx(76.5)
    assert np.ptp(corners @ [1, 1]) / np.sqrt(2) == pytest.approx(90.6)


def test_fit_from_cloud_with_one_side_missing_and_no_placement():
    result = fitting.fit(hex_frustum, START, sample(lambda p: p[:, 0] < 25))
    assert result.dimensions == pytest.approx(TRUE, abs=0.3)
    assert (result.placement["yaw_deg"] - PLACE["yaw_deg"]) % 60 == pytest.approx(0, abs=0.5) \
        or (result.placement["yaw_deg"] - PLACE["yaw_deg"]) % 60 == pytest.approx(60, abs=0.5)


def test_marks_alone_are_enough():
    views = cameras()
    result = fitting.fit(hex_frustum, START, [], {"x": 10, "y": -5, "yaw_deg": 6},
                         all_marks(views), views)
    assert result.dimensions == pytest.approx(TRUE, abs=0.05)
    assert max(e.max() for e in result.mark_error.values()) < 0.05


def test_unmeasured_dimension_is_reported():
    def shape(d):
        return hex_frustum(d)
    result = fitting.fit(lambda d: shape({k: d[k] for k in TRUE}), {**START, "spare": 5.0},
                         sample(lambda p: p[:, 2] > 0), PLACE)
    assert result.undetermined == ["spare"]
    assert "spare" in fitting.report(result, {**START, "spare": 5.0})


def test_concave_shape_and_unregistered_photo_are_rejected():
    waist = lambda d: shapes.stack([(0, shapes.rectangle(20, 20)), (5, shapes.rectangle(10, 10)),
                                    (10, shapes.rectangle(20, 20))])
    with pytest.raises(ValueError, match="convex"):
        fitting.fit(waist, {"a": 1.0}, np.zeros((5, 3)), PLACE)
    with pytest.raises(ValueError, match="not registered"):
        fitting.fit(hex_frustum, START, np.zeros((5, 3)), PLACE, {"x.jpg": [[1, 2]]}, {})
