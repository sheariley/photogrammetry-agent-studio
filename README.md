# Photogrammetry Agent Studio

Turn photos of a real object into 3D models you can print or edit: STL, 3MF and STEP.

The studio is a small Python command line tool built on [COLMAP](https://colmap.github.io/) and [CadQuery](https://cadquery.readthedocs.io/). It is designed to be operated with a coding agent such as Claude Code, which can read scale marks from photos, describe an object's shape in code, and check the result against the pictures. Every step is also an ordinary command you can run yourself.

## Two ways to get a model

| | Scan | CAD |
|---|---|---|
| Best for | Organic, irregular shapes | Geometric or symmetric objects |
| How it works | Builds a mesh directly from the photos | Fits a parametric shape to the scan |
| Result | Closed mesh; its STEP file is only triangles | Clean solid with true flat faces and named dimensions |
| Output files | `<name>-scan.*` | `<name>.*` |

The CAD route exists because plain, smooth surfaces scan poorly. Building an object's symmetry into the shape lets its well-photographed sides fill in for the rest.

## Requirements

- Linux or WSL2, with conda
- An NVIDIA GPU whose driver supports CUDA 12.9 or newer

Developed on WSL2 with 8 GB of RAM and an 8 GB GPU.

## Setup

```bash
conda env create -f environment.yml
conda activate photogrammetry
```

## Usage

```bash
python studio.py new my-object        # creates projects/my-object/images
# copy your photos into that folder
python studio.py run my-object        # photos to scan mesh
python studio.py status               # list projects and finished stages
```

Results go to `projects/my-object/output/`.

Photos alone carry no real-world size. To get millimetres, include a ruler in the scene and record two points on it in `projects/my-object/project.json`. Otherwise the files are named `-unscaled`.

For the CAD route, describe the shape in `projects/my-object/model.py`, then:

```bash
python studio.py fit my-object        # suggest dimensions from the scan
python studio.py overlay my-object    # draw the model over the photos to check it
python studio.py cad my-object        # export STEP, STL and 3MF
```

[`projects/pyramid-prism`](projects/pyramid-prism) is a worked example of both files. [AGENTS.md](AGENTS.md) documents the file formats, the full workflow and the design decisions, for agents and people alike.

## Taking good photos

- Take 30 or more, evenly spaced around the object, at both low and high angles.
- Stay on one lens and zoom level.
- Give plain surfaces some texture, such as pen marks or speckles.
- Keep the object, ruler and background still between shots.
- Undersides that no photo shows are guessed.

## What is tracked in git

Only each project's `model.py` and `project.json`. Photos, intermediate files and exported models are ignored, so back up your photos separately. The example's dimensions can be exported with `cad`, but rerunning its scan needs the original photos.

## Tests

```bash
python -m pytest tests
```

They use synthetic data, so they need neither a GPU nor photos.

## License

[MIT](LICENSE)
