"""Fit a parametric, convex, flat-faced shape to a scan.

Evidence is the dense cloud, corners marked in photos, or both. The shape is a
function from a dict of dimensions to faces (see shapes.py), so any symmetry
built into that function is imposed on the fit.
"""
from dataclasses import dataclass

import numpy as np

CLOUD_SIGMA = 0.2   # mm, typical scan noise
MARK_SIGMA = 0.6    # mm, typical error of a corner marked by eye
MAX_POINTS = 15000


@dataclass
class Fit:
    dimensions: dict
    placement: dict
    cloud_error: np.ndarray   # mm, per point used
    cloud_z: np.ndarray       # height of those points
    mark_error: dict          # photo -> mm, per marked corner
    undetermined: list        # parameters the evidence says nothing about


def face_planes(faces):
    """Outward unit normals and offsets. Raises if the shape is not convex."""
    normals, offsets = [], []
    for face in faces:
        n = np.cross(face - np.roll(face, 1, 0), np.roll(face, -1, 0) - face).sum(0)
        n /= np.linalg.norm(n)
        normals.append(n)
        offsets.append((face @ n).mean())
    return np.array(normals), np.array(offsets)


def check_convex(faces, tolerance=0.01):
    normals, offsets = face_planes(faces)
    corners = np.vstack(faces)
    if (corners @ normals.T - offsets).max() > tolerance:
        raise ValueError("fitting needs a convex shape with flat faces wound outward")


def to_table(points, placement):
    a = np.radians(placement["yaw_deg"])
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return points @ turn.T + [placement["x"], placement["y"], 0]


def cloud_distance(faces, placement, points):
    """Signed distance to the nearest face plane, negative inside."""
    normals, offsets = face_planes([to_table(f, placement) for f in faces])
    return (points @ normals.T - offsets).max(1)


def visible_corners(faces, placement, eye):
    """Corners on a face turned towards the camera."""
    placed = [to_table(f, placement) for f in faces]
    normals, offsets = face_planes(placed)
    corners = np.vstack([f for f, n, d in zip(placed, normals, offsets) if n @ eye > d])
    return corners


def fit(shape, dimensions, points, placement=None, marks=None, cameras=None, seed=0):
    """Fit dimensions and placement, starting from the given values.

    points: cloud near the object in the table frame, without the table itself.
    marks: {photo: [[x, y], ...]}, each matched to the nearest visible corner.
    cameras: {photo: (eye position, function from 3D point to pixel)}.
    Without a placement, the object is located from the cloud.
    """
    from scipy.optimize import least_squares
    names = list(dimensions)
    marks = {photo: np.array(m, float) for photo, m in (marks or {}).items() if len(m)}
    missing = [photo for photo in marks if photo not in (cameras or {})]
    if missing:
        raise ValueError(f"marked photos not registered by COLMAP: {missing}")
    try:
        check_convex(shape(dimensions))
    except ValueError as error:
        raise ValueError(f"starting DIMENSIONS are unusable: {error}") from None
    points = np.asarray(points, float).reshape(-1, 3)
    if len(points) > MAX_POINTS:
        points = points[np.random.default_rng(seed).choice(len(points), MAX_POINTS, replace=False)]
    if placement is None and len(points) == 0:
        raise ValueError("no PLACEMENT and no cloud points to locate the object with")

    def unpack(q):
        return dict(zip(names, q)), dict(zip(("x", "y", "yaw_deg"), q[len(names):]))

    def mark_residuals(faces, place):
        """Millimetre offsets at each corner, from pixels and viewing distance."""
        out = {}
        for photo, pixels in marks.items():
            eye, project = cameras[photo]
            corners = visible_corners(faces, place, eye)
            seen = np.array([project(c) for c in corners])
            rows = []
            for pixel in pixels:
                i = np.argmin(np.linalg.norm(seen - pixel, axis=1))
                # Pixels per mm, from a 1 mm step sideways to the view.
                side = np.cross(corners[i] - eye, [0, 0, 1.0])
                side /= np.linalg.norm(side)
                density = np.linalg.norm(project(corners[i] + side) - seen[i])
                rows.append((seen[i] - pixel) / density)
            out[photo] = np.array(rows)
        return out

    def residuals(q):
        dims, place = unpack(q)
        faces = shape(dims)
        parts = [cloud_distance(faces, place, points) / CLOUD_SIGMA] if len(points) else []
        parts += [r.ravel() / MARK_SIGMA for r in mark_residuals(faces, place).values()]
        return np.concatenate(parts) if parts else np.zeros(1)

    if placement:
        starts = [placement]
    else:
        middle = (np.percentile(points[:, :2], 2, 0) + np.percentile(points[:, :2], 98, 0)) / 2
        starts = [{"x": middle[0], "y": middle[1], "yaw_deg": yaw} for yaw in range(0, 180, 15)]
    scale = [max(abs(dimensions[n]) * 0.05, 0.5) for n in names] + [1, 1, 1]

    def solve(start, evaluations):
        q0 = [dimensions[n] for n in names] + [start[k] for k in ("x", "y", "yaw_deg")]
        return least_squares(residuals, q0, loss="cauchy", f_scale=2, x_scale=scale,
                             max_nfev=evaluations)

    if len(starts) > 1:  # rank the headings briefly, then finish the best one
        rough = min((solve(s, 12) for s in starts), key=lambda r: r.cost)
        dimensions, starts = unpack(rough.x)
        starts = [starts]
    best = solve(starts[0], 200)
    dims, place = unpack(best.x)
    faces = shape(dims)
    check_convex(faces, tolerance=0.1)
    influence = np.linalg.norm(best.jac, axis=0)
    return Fit(
        dimensions={n: float(v) for n, v in dims.items()},
        placement={n: float(v) for n, v in place.items()},
        cloud_error=np.abs(cloud_distance(faces, place, points)), cloud_z=points[:, 2],
        mark_error={k: np.linalg.norm(r, axis=1) for k, r in mark_residuals(faces, place).items()},
        undetermined=[n for n, v in zip(names + ["x", "y", "yaw_deg"], influence) if v < 1e-3])


def report(result, before):
    """Readable summary, ending in values to paste into model.py."""
    lines = []
    if len(result.cloud_error):
        e, z = result.cloud_error, result.cloud_z
        lines.append(f"cloud: {len(e)} points, median error {np.median(e):.2f} mm, "
                     f"{100 * np.mean(e < 0.5):.0f}% within 0.5 mm")
        cuts = np.linspace(z.min(), z.max() + 1e-9, 6)
        for low, high in zip(cuts, cuts[1:]):
            part = e[(z >= low) & (z < high)]
            if len(part):
                lines.append(f"  z {low:5.1f} to {high:5.1f}: {len(part):6d} points, "
                             f"median {np.median(part):.2f} mm")
    for photo, e in result.mark_error.items():
        lines.append(f"marks in {photo}: {len(e)}, median {np.median(e):.2f} mm, worst {e.max():.2f} mm")
    if result.undetermined:
        lines.append(f"WARNING: nothing measures {result.undetermined}; mark corners that do")
    lines.append("DIMENSIONS = {")
    for name, value in result.dimensions.items():
        lines.append(f'    "{name}": {value:.2f},  # was {before[name]:.2f}')
    lines.append("}")
    inside = ", ".join(f'"{k}": {v:.2f}' for k, v in result.placement.items())
    lines.append(f"PLACEMENT = {{{inside}}}")
    return "\n".join(lines)
