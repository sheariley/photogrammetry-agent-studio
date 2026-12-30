#!/usr/bin/env python3
"""Photogrammetry studio: photos in projects/<name>/images -> STL / 3MF / STEP.

    python studio.py new <name>
    python studio.py status
    python studio.py run <name> [--from STAGE] [--to STAGE]   scan -> mesh
    python studio.py cad <name>       build projects/<name>/model.py
    python studio.py fit <name>       fit model.py's DIMENSIONS to the scan
    python studio.py overlay <name>   draw model.py's edges over the photos
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECTS = ROOT / "projects"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

DEFAULTS = {
    # Long edge in pixels, and matching window radius, for dense stereo. Small
    # images with a wide window fill plain surfaces; for richly textured objects
    # 2000 and 5 give finer detail but take several times longer.
    "dense_image_size": 1000,
    "dense_window_radius": 9,
    # Known real-world distances; see AGENTS.md. Empty means unscaled output.
    "scale_references": [],
    # Points closer to the table than this fraction of the scene are dropped.
    "table_margin": 0.004,
    # Triangle budget for the faceted STEP of a scan.
    "step_faces": 1500,
    # Photos in images/ that sfm skips, such as detail shots of another setup.
    "exclude_photos": [],
    # For "fit": {photo: [[x, y], ...]} pixels of the object's corners, and the
    # height in mm below which cloud points are ignored (null: just above the table).
    "marked_corners": {},
    "fit_min_z": None,
}


# ---------------------------------------------------------------- projects

class Project:
    def __init__(self, name, root=PROJECTS):
        self.name = name
        self.dir = Path(root) / name
        self.images = self.dir / "images"
        self.work = self.dir / "work"
        self.output = self.dir / "output"
        if not self.images.is_dir():
            sys.exit(f"No such project: {self.images} does not exist")
        path = self.dir / "project.json"
        overrides = json.loads(path.read_text()) if path.exists() else {}
        unknown = set(overrides) - set(DEFAULTS)
        if unknown:
            sys.exit(f"{path}: unknown settings {sorted(unknown)}")
        self.cfg = {**DEFAULTS, **overrides}

    def photos(self):
        return sorted(p for p in self.images.iterdir() if p.suffix.lower() in IMAGE_EXTS
                      and p.name not in self.cfg["exclude_photos"])


def colmap(command, **options):
    """Run a COLMAP command. Double underscores in option names become dots."""
    args = ["colmap", command]
    for key, value in options.items():
        args += [f"--{key.replace('__', '.')}", str(value)]
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def lens_groups(photos):
    """Group photos by size and EXIF focal length, so each lens gets its own camera."""
    from PIL import Image
    groups = {}
    for photo in photos:
        with Image.open(photo) as im:
            exif = im.getexif().get_ifd(0x8769)
            # 35 mm equivalent focal length. FocalLength wobbles with autofocus.
            focal = exif.get(41989) or exif.get(37386)
            groups.setdefault((im.size, focal and float(focal)), []).append(photo.name)
    return groups


def fresh_dir(path):
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path


# ------------------------------------------------------- COLMAP text models

def quat_to_matrix(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def read_model(folder):
    """Return {image name: (R, t, (f, cx, cy, k))} for a SIMPLE_RADIAL text model."""
    cameras = {}
    for line in (folder / "cameras.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            cid, model, _, _, *params = line.split()
            if model != "SIMPLE_RADIAL":
                raise ValueError(f"unsupported camera model {model}")
            cameras[cid] = tuple(map(float, params))
    lines = [l for l in (folder / "images.txt").read_text().splitlines() if not l.startswith("#")]
    poses = {}
    for line in lines[::2]:  # every second line lists 2D points
        if not line.strip():
            continue
        _, qw, qx, qy, qz, tx, ty, tz, cid, name = line.split(maxsplit=9)
        poses[name] = (quat_to_matrix(*map(float, (qw, qx, qy, qz))),
                       np.array([float(tx), float(ty), float(tz)]), cameras[cid])
    return poses


def pixel_ray(pixel, camera):
    """Undistorted normalized coordinates of an original-photo pixel."""
    f, cx, cy, k = camera
    distorted = np.array([(pixel[0] - cx) / f, (pixel[1] - cy) / f])
    u = distorted.copy()
    for _ in range(50):
        u = distorted / (1 + k * (u @ u))
    return u


def project_point(X, pose):
    R, t, (f, cx, cy, k) = pose
    p = R @ X + t
    u = p[:2] / p[2]
    return f * u * (1 + k * (u @ u)) + np.array([cx, cy])


def triangulate(observations, poses):
    """Triangulate {image name: [x, y]}. Returns (point, worst pixel error)."""
    missing = [n for n in observations if n not in poses]
    if missing:
        raise ValueError(f"photos not registered by COLMAP: {missing}")
    if len(observations) < 2:
        raise ValueError("a scale point must be marked in at least two photos")
    rows = []
    for name, pixel in observations.items():
        R, t, camera = poses[name]
        P = np.column_stack([R, t])
        u = pixel_ray(pixel, camera)
        rows += [u[0] * P[2] - P[0], u[1] * P[2] - P[1]]
    X = np.linalg.svd(np.array(rows))[2][-1]
    X = X[:3] / X[3]
    error = max(np.linalg.norm(project_point(X, poses[n]) - px) for n, px in observations.items())
    return X, error


def compute_scale(references, poses):
    """Millimetres per reconstruction unit, averaged over the references."""
    scales = []
    for ref in references:
        (a, ea), (b, eb) = (triangulate(obs, poses) for obs in ref["points"])
        scales.append(ref["mm"] / np.linalg.norm(a - b))
        print(f"scale '{ref['name']}': {scales[-1]:.4f} mm/unit, "
              f"worst reprojection {max(ea, eb):.1f} px")
    if len(scales) > 1:
        print(f"scale spread between references: {100 * np.ptp(scales) / np.mean(scales):.2f}%")
    return float(np.mean(scales))


# ---------------------------------------------------------------- geometry

def fit_plane(points, tolerance, iterations=1000, seed=0):
    """RANSAC plane (unit normal, offset) with normal . x = offset."""
    rng = np.random.default_rng(seed)
    sample = points[rng.choice(len(points), min(len(points), 20000), replace=False)]
    best, best_count = None, -1
    for _ in range(iterations):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-12:
            continue
        n /= length
        count = np.count_nonzero(np.abs(sample @ n - a @ n) < tolerance)
        if count > best_count:
            best, best_count = (n, a @ n), count
    n, d = best
    for _ in range(3):
        inliers = points[np.abs(points @ n - d) < tolerance]
        center = inliers.mean(0)
        n = np.linalg.eigh(np.cov((inliers - center).T))[1][:, 0]
        d = center @ n
    return n, d


def table_frame(normal, offset, camera_centers):
    """Rotation and translation putting the table at z=0 with the cameras above."""
    if np.median(camera_centers @ normal - offset) < 0:
        normal, offset = -normal, -offset
    x = np.cross([0, 1, 0] if abs(normal[1]) < 0.9 else [1, 0, 0], normal)
    x /= np.linalg.norm(x)
    R = np.array([x, np.cross(normal, x), normal])
    return R, np.array([0, 0, -offset])


def view_focus(poses):
    """Point nearest to all optical axes: where the photographer was aiming."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for R, t, _ in poses:
        M = np.eye(3) - np.outer(R[2], R[2])
        A += M
        b += M @ (-R.T @ t)
    return np.linalg.solve(A, b)


def cut_out_object(mesh, focus, margin):
    """Closed solid of the object standing on the table (z=0) nearest the focus.

    The scene is cut just above the table noise, the cut is closed flat, and
    then lowered back onto the table.
    """
    import pymeshlab
    import trimesh
    cut = mesh.slice_plane([0, 0, margin], [0, 0, 1])
    cut.merge_vertices()
    parts = cut.split(only_watertight=False)
    if len(parts) == 0:
        raise ValueError("nothing found above the table")
    reach = np.linalg.norm(cut.extents)

    def score(part):
        distance = np.linalg.norm(part.bounds.mean(0)[:2] - focus[:2]) / reach
        return part.area * np.exp(-(distance / 0.15) ** 2)

    part = max(parts, key=score)
    ms = pymeshlab.MeshSet(verbose=False)
    ms.add_mesh(pymeshlab.Mesh(part.vertices, part.faces))
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    ms.meshing_close_holes(maxholesize=100000, selfintersection=False)
    m = ms.current_mesh()
    vertices = m.vertex_matrix().copy()
    vertices[vertices[:, 2] < margin * 1.001, 2] = 0
    solid = trimesh.Trimesh(vertices, m.face_matrix())
    trimesh.repair.fix_normals(solid)
    return solid


def write_step(mesh, path, faces):
    """Faceted STEP solid: decimated triangles, coplanar neighbours merged."""
    import cadquery as cq
    import pymeshlab
    ms = pymeshlab.MeshSet(verbose=False)
    ms.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
    if len(mesh.faces) > faces:
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=faces, preservenormal=True, preservetopology=True, planarquadric=True)
    m = ms.current_mesh()
    vertices = [cq.Vector(*map(float, v)) for v in m.vertex_matrix()]
    polygons = [cq.Face.makeFromWires(cq.Wire.makePolygon([vertices[i] for i in f], close=True))
                for f in m.face_matrix()]
    solid = cq.Solid.makeSolid(cq.Shell.makeShell(polygons)).clean()
    cq.exporters.export(cq.Workplane(solid), str(path))
    return solid


# ------------------------------------------------------------------ stages

def stage_sfm(p):
    """Camera poses: work/database.db, work/model (text)."""
    photos = p.photos()
    if len(photos) < 3:
        sys.exit(f"{p.images}: need at least 3 photos, found {len(photos)}")
    p.work.mkdir(exist_ok=True)
    db = p.work / "database.db"
    db.unlink(missing_ok=True)
    sparse = fresh_dir(p.work / "sparse")
    # One extractor run per lens: each run adds one shared camera to the database.
    for (size, focal), names in lens_groups(photos).items():
        print(f"lens group: {size[0]}x{size[1]}, focal {focal}, {len(names)} photos")
        listing = p.work / "image_list.txt"
        listing.write_text("\n".join(names) + "\n")
        colmap("feature_extractor", database_path=db, image_path=p.images,
               image_list_path=listing, ImageReader__single_camera=1,
               ImageReader__camera_model="SIMPLE_RADIAL",
               # Affine-aware features (CPU only) register steep, low-texture views
               # that plain GPU SIFT misses. Threads and size are capped for RAM.
               SiftExtraction__estimate_affine_shape=1,
               SiftExtraction__domain_size_pooling=1,
               FeatureExtraction__num_threads=2, FeatureExtraction__max_image_size=2400)
    colmap("exhaustive_matcher", database_path=db, FeatureMatching__guided_matching=1)
    colmap("mapper", database_path=db, image_path=p.images, output_path=sparse)
    best, best_poses = None, {}
    for candidate in sorted(sparse.iterdir()):
        text = fresh_dir(p.work / "candidate")
        colmap("model_converter", input_path=candidate, output_path=text, output_type="TXT")
        poses = read_model(text)
        if len(poses) > len(best_poses):
            best, best_poses = candidate, poses
            shutil.rmtree(p.work / "model", ignore_errors=True)
            text.rename(p.work / "model")
    shutil.rmtree(p.work / "candidate", ignore_errors=True)
    if best is None:
        sys.exit("COLMAP could not register any photos")
    (p.work / "best_model.txt").write_text(best.name)
    print(f"registered {len(best_poses)} of {len(photos)} photos")
    for name in sorted({q.name for q in photos} - set(best_poses)):
        print(f"  not registered: {name}")


def stage_dense(p):
    """Dense point cloud work/dense/fused.ply and scene mesh work/dense/delaunay.ply."""
    dense = fresh_dir(p.work / "dense")
    best = (p.work / "best_model.txt").read_text().strip()
    colmap("image_undistorter", image_path=p.images, input_path=p.work / "sparse" / best,
           output_path=dense, output_type="COLMAP", max_image_size=p.cfg["dense_image_size"])
    # Cache sizes are in GB; COLMAP's default of 32 exceeds this machine's RAM.
    colmap("patch_match_stereo", workspace_path=dense, workspace_format="COLMAP",
           PatchMatchStereo__geom_consistency="true", PatchMatchStereo__cache_size=3,
           PatchMatchStereo__window_radius=p.cfg["dense_window_radius"],
           PatchMatchStereo__window_step=2, PatchMatchStereo__filter_min_ncc=0.05)
    colmap("stereo_fusion", workspace_path=dense, workspace_format="COLMAP",
           input_type="geometric", output_path=dense / "fused.ply", StereoFusion__use_cache=1,
           StereoFusion__cache_size=3, StereoFusion__min_num_pixels=3,
           StereoFusion__max_normal_error=25, StereoFusion__max_depth_error=0.02)
    # Uses camera visibility, so it bridges unseen areas where Poisson balloons.
    colmap("delaunay_mesher", input_path=dense, output_path=dense / "delaunay.ply",
           DelaunayMeshing__quality_regularization=5, DelaunayMeshing__max_proj_dist=5)


def scan_frame(p):
    """Millimetre scale and table-aligned frame of a scan, plus the camera poses.

    A reconstruction point X maps to R @ (scale * X) + t, with the table at z=0.
    """
    import trimesh
    poses = read_model(p.work / "model")
    refs = p.cfg["scale_references"]
    scale = compute_scale(refs, poses) if refs else 1.0
    points = np.asarray(trimesh.load(p.work / "dense" / "fused.ply").vertices) * scale
    centers = np.array([-R.T @ t for R, t, _ in poses.values()]) * scale
    focus = view_focus(poses.values()) * scale
    # Fit near the subject only, so far background cannot win the plane fit.
    reach = np.median(np.linalg.norm(centers - focus, axis=1))
    near = points[np.linalg.norm(points - focus, axis=1) < reach]
    margin = p.cfg["table_margin"] * reach
    R, t = table_frame(*fit_plane(near, margin / 2), centers)
    return poses, scale, R, t, R @ focus + t, margin


def stage_mesh(p):
    """Scaled, table-aligned, closed mesh: work/mesh.ply, work/mesh.json."""
    import trimesh
    _, scale, R, t, focus, margin = scan_frame(p)
    scene = trimesh.load(p.work / "dense" / "delaunay.ply")
    scene = trimesh.Trimesh(np.asarray(scene.vertices) * scale @ R.T + t, scene.faces)
    mesh = cut_out_object(scene, focus, margin)
    mesh.apply_translation([*-mesh.bounds.mean(0)[:2], 0])
    mesh.export(p.work / "mesh.ply")
    scaled = bool(p.cfg["scale_references"])
    info = {"scaled": scaled, "watertight": bool(mesh.is_watertight),
            "size": mesh.extents.round(3).tolist(), "faces": len(mesh.faces)}
    (p.work / "mesh.json").write_text(json.dumps(info, indent=2))
    print(info)
    if not scaled:
        print("WARNING: no scale_references in project.json, so units are arbitrary")


def stage_export(p):
    """output/<name>-scan.stl, .3mf, .step and scan-preview.png."""
    import trimesh
    mesh = trimesh.load(p.work / "mesh.ply")
    info = json.loads((p.work / "mesh.json").read_text())
    p.output.mkdir(exist_ok=True)
    stem = f"{p.name}-scan" + ("" if info["scaled"] else "-unscaled")
    mesh.units = "mm"
    mesh.export(p.output / f"{stem}.stl")
    mesh.export(p.output / f"{stem}.3mf")
    render_preview(mesh, p.output / "scan-preview.png")
    if mesh.is_watertight:
        solid = write_step(mesh, p.output / f"{stem}.step", p.cfg["step_faces"])
        print(f"STEP: {len(solid.Faces())} faces, valid={solid.isValid()}, "
              f"volume {solid.Volume():.0f} vs mesh {mesh.volume:.0f}")
    else:
        print("WARNING: mesh is not watertight, STEP skipped")
    print(f"wrote {p.output}")


def render_preview(mesh, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(15, 5))
    light = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    shade = 0.25 + 0.7 * np.clip(mesh.face_normals @ light, 0, 1)
    for i, (elev, azim) in enumerate([(25, -60), (0, -90), (90, -90)]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d", proj_type="ortho")
        ax.add_collection3d(Poly3DCollection(
            mesh.triangles, facecolors=np.column_stack([shade] * 3), linewidths=0))
        lo, hi = mesh.bounds
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
        ax.set_box_aspect(tuple(mesh.extents))
        ax.view_init(elev, azim)
    fig.savefig(path, dpi=80, bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------------- parametric models

def load_model(p):
    import importlib.util
    path = p.dir / "model.py"
    if not path.exists():
        sys.exit(f"{path} does not exist")
    spec = importlib.util.spec_from_file_location("project_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_cad(p):
    """output/<name>.step, .stl, .3mf and preview.png from model.py's build()."""
    import cadquery as cq
    import trimesh
    solid = load_model(p).build()
    if not solid.isValid() or solid.Volume() <= 0:
        sys.exit("model.py did not produce a valid solid")
    p.output.mkdir(exist_ok=True)
    cq.exporters.export(cq.Workplane(solid), str(p.output / f"{p.name}.step"))
    vertices, triangles = solid.tessellate(0.05, 0.1)
    mesh = trimesh.Trimesh([v.toTuple() for v in vertices], triangles)
    mesh.units = "mm"
    mesh.export(p.output / f"{p.name}.stl")
    mesh.export(p.output / f"{p.name}.3mf")
    render_preview(mesh, p.output / "preview.png")
    print(f"{len(solid.Faces())} faces, size {mesh.extents.round(2)}, "
          f"volume {solid.Volume():.0f} mm3, watertight={mesh.is_watertight}")


def fit_model(p):
    """Print DIMENSIONS and PLACEMENT for model.py, fitted to the scan."""
    import trimesh
    import fitting
    model = load_model(p)
    if not (hasattr(model, "faces") and hasattr(model, "DIMENSIONS")):
        sys.exit("fit needs model.py to define DIMENSIONS and faces(dimensions)")
    if not p.cfg["scale_references"]:
        sys.exit("fit needs scale_references in project.json, or sizes mean nothing")
    poses, scale, R, t, focus, margin = scan_frame(p)
    cameras = {name: (R @ (-pose[0].T @ pose[1] * scale) + t,
                      lambda X, pose=pose: project_point((X - t) @ R / scale, pose))
               for name, pose in poses.items()}
    points = np.asarray(trimesh.load(p.work / "dense" / "fused.ply").vertices) * scale @ R.T + t
    placement = getattr(model, "PLACEMENT", None)
    middle = [placement["x"], placement["y"]] if placement else focus[:2]
    corners = np.vstack(model.faces(model.DIMENSIONS))
    radius = 1.15 * np.linalg.norm(corners[:, :2], axis=1).max()
    low = p.cfg["fit_min_z"] if p.cfg["fit_min_z"] is not None else 3 * margin
    near = ((np.linalg.norm(points[:, :2] - middle, axis=1) < radius)
            & (points[:, 2] > low) & (points[:, 2] < 1.15 * corners[:, 2].max()))
    result = fitting.fit(model.faces, model.DIMENSIONS, points[near], placement,
                         p.cfg["marked_corners"], cameras)
    print(fitting.report(result, model.DIMENSIONS))
    return result


def draw_overlay(p):
    """output/overlay/<photo>: model.py's edges, placed by its PLACEMENT."""
    from PIL import Image, ImageDraw
    model = load_model(p)
    place = model.PLACEMENT
    c, s = np.cos(np.radians(place["yaw_deg"])), np.sin(np.radians(place["yaw_deg"]))
    turn, shift = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.array([place["x"], place["y"], 0])
    poses, scale, R, t, _, _ = scan_frame(p)
    folder = p.output / "overlay"
    folder.mkdir(parents=True, exist_ok=True)
    curves = [np.array([v.toTuple() for v in e.positions(np.linspace(0, 1, 20))])
              for e in model.build().Edges()]
    curves = [((curve @ turn.T + shift - t) @ R) / scale for curve in curves]
    for name, pose in poses.items():
        with Image.open(p.images / name) as im:
            im = im.convert("RGB")
        draw = ImageDraw.Draw(im)
        for curve in curves:
            draw.line([tuple(project_point(X, pose)) for X in curve], fill=(255, 0, 60), width=5)
        im.thumbnail((1600, 1600))
        im.save(folder / f"{Path(name).stem}.jpg")
    print(f"wrote {len(poses)} photos to {folder}")


STAGES = {"sfm": stage_sfm, "dense": stage_dense, "mesh": stage_mesh, "export": stage_export}


# --------------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(description="Photos to 3D models")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("new", help="create a project").add_argument("name")
    sub.add_parser("status", help="list projects and finished stages")
    run = sub.add_parser("run", help="run pipeline stages")
    run.add_argument("name")
    run.add_argument("--from", dest="first", choices=STAGES, default="sfm")
    run.add_argument("--to", dest="last", choices=STAGES, default="export")
    sub.add_parser("cad", help="export model.py").add_argument("name")
    sub.add_parser("fit", help="fit model.py to the scan").add_argument("name")
    sub.add_parser("overlay", help="draw model.py over the photos").add_argument("name")
    args = parser.parse_args(argv)

    if args.command == "new":
        if Path(args.name).name != args.name or args.name.startswith("."):
            sys.exit("Project name must be a plain directory name")
        images = PROJECTS / args.name / "images"
        images.mkdir(parents=True)
        print(f"Put photos in {images}")
    elif args.command == "status":
        for folder in sorted(d for d in PROJECTS.iterdir() if (d / "images").is_dir()):
            p = Project(folder.name)
            done = [s for s, f in {"sfm": p.work / "model", "dense": p.work / "dense/fused.ply",
                                   "mesh": p.work / "mesh.ply", "export": p.output / "scan-preview.png",
                                   "cad": p.output / f"{p.name}.step"}.items()
                    if f.exists()]
            print(f"{p.name}: {len(p.photos())} photos, scale references: "
                  f"{len(p.cfg['scale_references'])}, done: {', '.join(done) or 'nothing'}")
    elif args.command == "cad":
        build_cad(Project(args.name))
    elif args.command == "fit":
        fit_model(Project(args.name))
    elif args.command == "overlay":
        draw_overlay(Project(args.name))
    else:
        names = list(STAGES)
        selected = names[names.index(args.first):names.index(args.last) + 1]
        if not selected:
            sys.exit("--from must not come after --to")
        project = Project(args.name)
        for name in selected:
            print(f"== {name}", flush=True)
            STAGES[name](project)


if __name__ == "__main__":
    main()
