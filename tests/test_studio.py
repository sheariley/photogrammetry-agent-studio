import json
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import studio


def look_at(center, target):
    z = (target - center) / np.linalg.norm(target - center)
    x = np.cross([0, 0, -1.0], z)
    x /= np.linalg.norm(x)
    R = np.array([x, np.cross(z, x), z])
    return R, -R @ center, (3000.0, 2000.0, 1126.0, 0.05)


@pytest.fixture
def poses():
    target = np.array([0, 0, 1.0])
    return {f"{i}.jpg": look_at(np.array([8 * np.cos(a), 8 * np.sin(a), 6.0]), target)
            for i, a in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False))}


def observe(X, poses, names):
    return {n: studio.project_point(np.array(X, float), poses[n]).tolist() for n in names}


def test_scale_recovers_known_distance(poses):
    names = ["0.jpg", "1.jpg", "2.jpg"]
    ref = {"name": "ruler", "mm": 100,
           "points": [observe([0, 0, 0], poses, names), observe([2, 0, 0], poses, names)]}
    assert studio.compute_scale([ref], poses) == pytest.approx(50, rel=1e-6)


def test_triangulate_rejects_unregistered_and_single_view(poses):
    with pytest.raises(ValueError, match="not registered"):
        studio.triangulate({"nope.jpg": [0, 0], "0.jpg": [0, 0]}, poses)
    with pytest.raises(ValueError, match="at least two"):
        studio.triangulate({"0.jpg": [0, 0]}, poses)


def test_view_focus(poses):
    assert studio.view_focus(poses.values()) == pytest.approx([0, 0, 1], abs=1e-6)


def test_unknown_setting_is_rejected(tmp_path):
    (tmp_path / "a" / "images").mkdir(parents=True)
    (tmp_path / "a" / "project.json").write_text(json.dumps({"tpyo": 1}))
    with pytest.raises(SystemExit, match="tpyo"):
        studio.Project("a", root=tmp_path)


def test_lens_groups_split_by_focal_length(tmp_path):
    from PIL import Image
    paths = []
    for i, focal in enumerate([23, 69, 69]):
        exif = Image.Exif()
        exif.get_ifd(0x8769)[41989] = focal
        paths.append(tmp_path / f"{i}.jpg")
        Image.new("RGB", (40, 30)).save(paths[-1], exif=exif)
    assert sorted(map(len, studio.lens_groups(paths).values())) == [1, 2]


def test_mesh_and_export_on_synthetic_scene(tmp_path, poses, monkeypatch):
    """A 2x2x2 box on a tilted table, 1 unit = 10 mm, plus a distractor."""
    project_dir = tmp_path / "box"
    (project_dir / "images").mkdir(parents=True)
    (project_dir / "work" / "dense").mkdir(parents=True)
    names = ["0.jpg", "1.jpg", "2.jpg"]
    ref = {"name": "edge", "mm": 20,
           "points": [observe([-1, -1, 0], poses, names), observe([1, -1, 0], poses, names)]}
    (project_dir / "project.json").write_text(json.dumps({"scale_references": [ref]}))
    p = studio.Project("box", root=tmp_path)

    # Height field: open underneath, like a real scan.
    n = 241
    x, y = np.meshgrid(np.linspace(-6, 6, n), np.linspace(-6, 6, n), indexing="ij")
    z = np.random.default_rng(0).normal(0, 0.003, x.shape)
    z[(abs(x) <= 1.001) & (abs(y) <= 1.001)] += 2
    z[(abs(x - 4) < 0.6) & (abs(y - 4) < 0.6)] += 1
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    # Rotate the world so the table is not conveniently at z=0.
    W = trimesh.transformations.rotation_matrix(0.7, [1, 2, 0.5])[:3, :3]
    V = np.column_stack([x.ravel(), y.ravel(), z.ravel()]) @ W.T
    scene = trimesh.Trimesh(V, np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])]))
    scene.export(p.work / "dense" / "delaunay.ply")
    trimesh.PointCloud(V).export(p.work / "dense" / "fused.ply")
    rotated = {name: (R @ W.T, t, cam) for name, (R, t, cam) in poses.items()}
    monkeypatch.setattr(studio, "read_model", lambda folder: rotated)
    studio.stage_mesh(p)
    studio.stage_export(p)

    mesh = trimesh.load(p.output / "box-scan.stl")
    assert mesh.is_watertight
    # The height field's walls lean out by one 0.5 mm grid cell.
    assert mesh.volume == pytest.approx(8400, rel=0.06)
    assert mesh.extents[2] == pytest.approx(20, abs=0.3)
    assert mesh.bounds[0][2] == pytest.approx(0, abs=0.01)
    import cadquery as cq
    solid = cq.importers.importStep(str(p.output / "box-scan.step")).val()
    assert solid.isValid() and solid.Volume() == pytest.approx(mesh.volume, rel=0.03)
    assert (p.output / "box-scan.3mf").stat().st_size > 0


def test_cad_export(tmp_path):
    (tmp_path / "part" / "images").mkdir(parents=True)
    (tmp_path / "part" / "model.py").write_text(
        "import cadquery as cq\ndef build():\n    return cq.Workplane().box(10, 20, 30).val()\n")
    p = studio.Project("part", root=tmp_path)
    studio.build_cad(p)
    assert trimesh.load(p.output / "part.stl").volume == pytest.approx(6000)
    assert (p.output / "part.step").exists() and (p.output / "part.3mf").exists()


def test_excluded_photos_are_skipped(tmp_path):
    images = tmp_path / "a" / "images"
    images.mkdir(parents=True)
    for name in ("1.jpg", "2.jpg"):
        (images / name).touch()
    (tmp_path / "a" / "project.json").write_text(json.dumps({"exclude_photos": ["2.jpg"]}))
    assert [f.name for f in studio.Project("a", root=tmp_path).photos()] == ["1.jpg"]
