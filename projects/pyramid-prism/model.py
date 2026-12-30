"""Pyramid prism, in mm, resting on z=0.

Eight-sided solid: four wide faces and four narrow corner facets, tapering from
a vertical band up to a point and down to a smaller base. "corner" dimensions
are across opposite corner facets, the others across opposite wide faces.
"""
import shapes

DIMENSIONS = {
    "apex_z": 64.8,
    "shoulder_z": 20.0,      # top of the vertical band
    "band_bottom_z": 13.4,
    "width": 76.5,           # at the band
    "corner_width": 90.6,
    "base_width": 52.5,      # at the table
    "base_corner_width": 62.6,
}

# Where the model sits in the table frame of the scan.
PLACEMENT = {"x": 23.47, "y": -117.63, "yaw_deg": 2.1}


def faces(d):
    band = shapes.cut_corner_square(d["width"], d["corner_width"])
    base = shapes.cut_corner_square(d["base_width"], d["base_corner_width"])
    return shapes.stack([(0, base), (d["band_bottom_z"], band), (d["shoulder_z"], band)],
                        apex_z=d["apex_z"])


def build():
    return shapes.solid(faces(DIMENSIONS))
