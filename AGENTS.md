# AGENTS.md

This file provides guidance to coding agents when working with code in this repository.

## Purpose

A photogrammetry studio. Each `projects/<name>/images/` holds photos of one object, which become 3D models (STL, 3MF, STEP) in `projects/<name>/output/`. Treat `images/` as read-only source data. `work/` and `output/` are generated and can be rebuilt.

## Commands

Everything runs in the `photogrammetry` conda env, so prefix commands with `conda run --no-capture-output -n photogrammetry`.

```bash
python studio.py status                      # projects and finished stages
python studio.py new <name>                  # create projects/<name>/images
python studio.py run <name>                  # all stages: sfm, dense, mesh, export
python studio.py run <name> --from mesh      # resume after changing settings
python studio.py cad <name>                  # export the hand-written model.py
python studio.py fit <name>                  # fit model.py's DIMENSIONS to the scan
python studio.py overlay <name>              # draw model.py's edges over the photos
python -m pytest tests                       # all tests; no GPU or photos needed
python -m pytest tests -k scale              # a single test by name
```

Create or update the environment (the variable is explained in the comment below):

```bash
# conda's cached shard index for conda-forge was months out of date on this machine,
# which made the solver pick a COLMAP build that could not start.
CONDA_REPODATA_USE_SHARDS=false conda env update -n photogrammetry -f environment.yml
```

`dense` takes about 4 minutes for 17 photos at the default settings and prints little; run it in the background. Check `nvidia-smi` and the newest files in `work/dense/stereo/depth_maps` before deciding it has hung.

## Two routes to a model

**Scan route** (`run`), for organic shapes. Writes `<name>-scan.*`. The STEP is only decimated triangles, so it is poor for CAD editing.

1. `sfm`: COLMAP camera poses. Photos are grouped by EXIF focal length and each lens gets its own camera, because phones switch lenses between shots.
2. `dense`: depth maps, fused cloud, and a Delaunay scene mesh. Delaunay was chosen over Poisson because Poisson balloons and stays open where nothing was photographed.
3. `mesh`: applies scale, fits the table plane, moves it to z=0, cuts out the object nearest to where the cameras aim, and closes it flat at the table. Undersides that no photo shows are therefore invented.
4. `export`.

**CAD route** (`cad`), for geometric or symmetric objects, and the way to get a clean STEP. Writes `<name>.*`. `projects/<name>/model.py` describes the object in mm, resting on z=0 and centred on the axis; `projects/pyramid-prism/model.py` is the example. It is split so that one description serves both export and fitting:

- `DIMENSIONS`: dict of named sizes. `PLACEMENT`: `x`, `y`, `yaw_deg` in the scan's table frame; may be left out before the first fit.
- `faces(d)`: dimensions to a list of faces, built with `shapes.py`. Only `fit` needs this.
- `build()`: returns the CadQuery solid. For shapes that `shapes.py` cannot express, write CadQuery here directly; `cad` and `overlay` need nothing else (`overlay` also needs `PLACEMENT`).

To make one:

1. Run the scan route through `dense`, with scale references set.
2. Write `faces(d)` with the object's symmetry built in, so well-photographed sides fill in for poor ones, and rough starting `DIMENSIONS`.
3. For plain or shadowed parts missing from the cloud, add `marked_corners` to `project.json` (`{photo: [[x, y], ...]}`, original pixels). Set `fit_min_z` to ignore cloud points below a height where they are only shadow noise.
4. Run `fit`. It prints values to paste into `model.py` and does not edit the file. It warns about dimensions that nothing measures.
5. Run `overlay` and look at the images. Edges should sit on the real ones in every photo, including ones without marks. A low fit error alone does not prove the shape is right.

`fitting.py` handles convex, flat-faced shapes only. Each mark is matched to the nearest visible corner, so starting values must be good enough for that to be the right one. On the prism, guesses within about 10% converged. Without a `PLACEMENT`, a near-symmetric object can come back turned, with dimension names swapped (the prism's `width` and `corner_width` at 45 degrees); it is the same solid, so just check the names.

The table frame comes from a fit to the cloud, so rerunning `sfm` or `dense` can shift it. Rerun `overlay` afterwards and update `PLACEMENT` if needed.

## Scale

Photogrammetry has no inherent units. Without `scale_references`, scan output is named `-unscaled`. Optional per-project settings go in `projects/<name>/project.json` and override `DEFAULTS` in `studio.py`:

```json
{"scale_references": [{
  "name": "ruler 1 cm to 10 cm", "mm": 90,
  "points": [
    {"a.jpg": [2375.0, 276.7], "b.jpg": [3055.0, 623.3]},
    {"a.jpg": [3167.3, 1083.7], "b.jpg": [3154.3, 1626.7]}
  ]}]}
```

`points` is the two ends of a known distance, each marked in at least two registered photos, in full-resolution pixels of the original photo. Crop and enlarge the photo to read them. The run prints the worst reprojection error; more than about 10 px suggests a misread mark. Use two references and at least three photos: on the prism, single photo pairs disagreed by 1.2%, while the two references agreed to 0.03%.

Caliper readings beat the scan. Hold measured dimensions fixed and refit the others. Only change the scale if several readings are off by the same ratio; otherwise the error is local to that part.

## Constraints

- The machine has 8 GB of GPU memory and WSL has about 8 GB of RAM. COLMAP's cache defaults to 32 GB, so keep the explicit `cache_size` and thread limits.
- The CUDA 12.9 COLMAP build is pinned because the newer builds need a newer NVIDIA driver.
- Plain, untextured surfaces reconstruct badly. The dense defaults (1000 px, wide window) are tuned for them. For richly textured objects, raise `dense_image_size` to 2000 and lower `dense_window_radius` to 5.
