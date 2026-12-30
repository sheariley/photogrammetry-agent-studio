"""Building blocks for projects/<name>/model.py: flat-faced solids in mm.

A shape is a list of faces; a face is an array of 3D corners in order. Keeping
faces as plain arrays lets fitting.py use the same description as the CAD export.
"""
import numpy as np


def regular_polygon(sides, across_flats):
    """Corners of a regular polygon with a flat facing +x."""
    angles = np.pi / sides * (2 * np.arange(sides) + 1)
    return across_flats / 2 / np.cos(np.pi / sides) * np.column_stack([np.cos(angles), np.sin(angles)])


def rectangle(length, width):
    x, y = length / 2, width / 2
    return np.array([[x, -y], [x, y], [-x, y], [-x, -y]])


def cut_corner_square(width, corner_width):
    """Square with 45 degree corner cuts, sized across flats and across the cuts."""
    a = width / 2
    b = corner_width / np.sqrt(2) - a
    return np.array([[a, b], [b, a], [-b, a], [-a, b], [-a, -b], [-b, -a], [b, -a], [a, -b]])


def stack(sections, apex_z=None):
    """Faces of a solid through [(z, corners), ...] from bottom to top.

    Sections are counterclockwise with equal corner counts. The solid ends in a
    point on the axis at apex_z, or in a flat top without it. Side faces are
    only flat if matching edges of neighbouring sections are parallel.
    """
    rings = [np.column_stack([xy, np.full(len(xy), float(z))]) for z, xy in sections]
    n = len(rings[0])
    if any(len(ring) != n for ring in rings):
        raise ValueError("all sections need the same number of corners")
    faces = [rings[0][::-1]]
    for low, high in zip(rings, rings[1:]):
        faces += [np.array([low[i], low[(i + 1) % n], high[(i + 1) % n], high[i]]) for i in range(n)]
    if apex_z is None:
        faces.append(rings[-1])
    else:
        apex = np.array([0, 0, float(apex_z)])
        faces += [np.array([rings[-1][i], rings[-1][(i + 1) % n], apex]) for i in range(n)]
    return faces


def raise_face(face, peak):
    """Replace a face by triangles meeting at a peak in front of it."""
    peak = np.asarray(peak, float)
    return [np.array([face[i], face[(i + 1) % len(face)], peak]) for i in range(len(face))]


def solid(faces):
    """CadQuery solid from a closed set of faces."""
    import cadquery as cq
    wires = [cq.Wire.makePolygon([cq.Vector(*map(float, v)) for v in face], close=True)
             for face in faces]
    return cq.Solid.makeSolid(cq.Shell.makeShell([cq.Face.makeFromWires(w) for w in wires]))
