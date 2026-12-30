"""Pyramid prism, in mm, resting on z=0.

Eight-sided solid: four wide faces and four narrow corner facets, tapering from
a vertical band up to a point and down to a smaller base. "corner" dimensions
are across opposite corner facets, the others across opposite wide faces.
"""
import shapes

# Dimensions marked "measured" were taken by hand. The rest were fitted to the scan
# with those held fixed.
DIMENSIONS = {
    "apex_z": 65.0,          # total height; measured
    "shoulder_z": 20.0,      # top of the vertical band; measured
    "band_bottom_z": 13.2,
    "width": 75.55,          # at the band; measured
    "corner_width": 90.2,
    "base_width": 53.0,      # at the table; measured, +/- 0.3
    "base_corner_width": 62.9,
}

# Where the model sits in the table frame of the scan.
PLACEMENT = {"x": 22.86, "y": -117.49, "yaw_deg": 1.79}


def faces(d):
    band = shapes.cut_corner_square(d["width"], d["corner_width"])
    base = shapes.cut_corner_square(d["base_width"], d["base_corner_width"])
    return shapes.stack([(0, base), (d["band_bottom_z"], band), (d["shoulder_z"], band)],
                        apex_z=d["apex_z"])


def build():
    return shapes.solid(faces(DIMENSIONS))
