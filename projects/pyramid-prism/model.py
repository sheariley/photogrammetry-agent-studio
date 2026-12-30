"""Pyramid prism, in mm, resting on z=0.

Eight-sided solid: four wide faces and four narrow corner facets, tapering from
a vertical band up to a point and down to a smaller base. Under the band, each wide
side is a shallow four-sided pyramid: triangles on the band edge, the base edge and
both sides, meeting at a peak. "corner" dimensions
are across opposite corner facets, the others across opposite wide faces.
"""
import numpy as np

import shapes

# All measured by hand. The scan and photos gave the shape and agree to within about
# 1 mm, so do not replace these with what "fit" suggests.
DIMENSIONS = {
    "apex_z": 65.0,          # total height
    "shoulder_z": 20.0,      # top of the vertical band
    "band_bottom_z": 12.5,   # band is 7.5 tall, +/- 0.1
    "width": 75.55,          # at the band
    "corner_width": 89.9,    # +/- 0.03
    "base_width": 53.0,      # at the table, +/- 0.3
    "base_corner_width": 62.0,
    # Peaks under the band, one per wide side.
    "peak_width": 68.0,      # across opposite peaks, +/- 0.1
    "peak_to_band": 10.0,    # to the middle of the band's lower edge
}

# Where the model sits in the table frame of the scan.
PLACEMENT = {"x": 22.86, "y": -117.49, "yaw_deg": 1.79}


def faces(d):
    band = shapes.cut_corner_square(d["width"], d["corner_width"])
    base = shapes.cut_corner_square(d["base_width"], d["base_corner_width"])
    faces = shapes.stack([(0, base), (d["band_bottom_z"], band), (d["shoulder_z"], band)],
                         apex_z=d["apex_z"])
    radius = d["peak_width"] / 2
    z = d["band_bottom_z"] - np.sqrt(d["peak_to_band"]**2 - (d["width"] / 2 - radius)**2)
    # faces[0] is the base; 1 to 8 are the undercut, corner facets and wide sides in turn.
    out = [faces[0], *faces[9:]]
    for i, face in enumerate(faces[1:9]):
        angle = np.pi / 4 * (i + 1)
        peak = [radius * np.cos(angle), radius * np.sin(angle), z]
        out += shapes.raise_face(face, peak) if i % 2 else [face]
    return out


def build():
    return shapes.solid(faces(DIMENSIONS))
