# RefBake

English | [简体中文](README.zh-CN.md) | [interactive gallery](https://nanhudev.github.io/refbake/)

[![RefBake comparison preview](docs/reveal.webp)](https://nanhudev.github.io/refbake/)

Single-view 3D reconstructions often leave a compass dial too blurry to read or wash out the motifs on a casket. Projecting the photo straight onto the mesh sharpens the front, then bleeds across the back when you rotate to see the reverse.

RefBake registers a reference photo to a static GLB mesh, tightens the silhouette, and bakes texture detail onto camera-visible surfaces while keeping occluded sides at their original mesh paint. Browse precomputed cases in the [interactive gallery](https://nanhudev.github.io/refbake/). That hosted page is a static sample viewer only and runs no uploads or live inference.

Across [documented benchmarks](docs/evaluation.md), RefBake lowers held-out 8-bit MAE from 40.46 to 34.17 across 5 synthetic shapes and 7 unseen yaw angles, and leaves mean MAE nearly flat from 48.31 to 48.12 across 4 uncalibrated museum photo pairs on 3 objects with 2 pairs improving and 2 getting worse.

## Quick start

Requires Python 3.11 or newer. The commands below clone the repository, create a Python 3.12 virtual environment, install the local Studio UI, and start the server.

```bash
git clone https://github.com/nanhudev/refbake.git
cd refbake
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[studio]"
refbake studio
```

Studio serves locally at `http://127.0.0.1:7861/` (pass `--port` to change it). The browser UI provides no manual pose controls. Supply `--pose YAW PITCH ROLL PERSPECTIVE` on the CLI when you want explicit camera angles.

To run the CLI on the built-in sample and write the full comparison kit into a new `demo-result` directory, run the command below.

```bash
refbake build refbake/studio/samples/painted/reference.png --mesh refbake/studio/samples/painted/input.glb --view front --compare -o demo-result
```

`refbake/studio/samples/painted/reference.png` is an already-processed preview image, and results vary across photographs, meshes, and lighting. The `-o` target must be a new or empty directory. For CLI usage alone, `pip install -e .` installs the core dependencies.

## How it works

Supplied-GLB mode (`refbake build <photo> --mesh <model.glb> -o <dir>`) is a classical geometry and image-processing algorithm independent of neural inference. It requires no PyTorch installation and no model downloads.

1. **Foreground matting** accepts PNG, JPEG, WEBP, and HEIF (with the `studio` extra). An explicit mask via `--alpha` takes precedence, then `--mask full`, then any existing PNG alpha channel. For opaque photos under `--mask auto`, RefBake calls an optional macOS 14+ Apple Vision helper compiled with `refbake setup --vision`, falling back to a simple LAB border-contrast mask otherwise (`--mask border` skips Apple Vision and uses the border mask directly).
2. **Camera registration** runs a seeded view search over yaw, pitch, roll, and perspective. Passing `--view front` initializes the search with a front prior while continuing to optimize the camera parameters around it. Passing `--view auto` searches more broadly, and `--pose YAW PITCH ROLL PERSPECTIVE` sets angles explicitly from the CLI.
3. **Silhouette refinement** computes multi-scale, normal-aware contour correspondences at 320x320 and applies a bounded, smooth, depth-preserving screen displacement. Back-facing vertices receive damped motion, local gradients are clamped to avoid flips, and steps are kept only when mask IoU improves (`--shape` scales the offset from `0` to `1`). A conservative geometry guard reduces vertex displacement whenever proposed motion would cause triangle foldovers or new strict crossings, keeping new crossings at 0 across 6 validated objects alongside 3 pre-existing crossings on compass, and it leaves existing mesh defects and watertightness outside its guarantee.
4. **Surface-space baking** unwraps a new UV atlas with `xatlas`, checks each texel against a depth buffer with slope-aware tolerance, and blends a two-band decomposition of the photo onto front-facing surfaces. Low frequencies feather earlier across grazing angles so fine markings survive on face-on views while occluded and back-facing texels retain original mesh paint (`--detail` scales transfer strength from `0` to `1`, `--size` accepts `512`, `768`, `1024`, `1536`, or `2048` with default `1024`).

## Output kit and input-view metrics

Every `refbake build` run writes `refined.glb`, a matted preview `reference.png`, and `report.json`. Adding `--compare` writes the full comparison kit so each stage can be inspected side by side in Studio or another GLB viewer.

- `refined.glb` stores the silhouette-fitted mesh with the visibility-gated diffuse bake.
- `naive.glb` projects the photo onto the same fitted mesh, UV atlas, and camera without visibility or grazing-angle attenuation.
- `coverage.glb` visualizes per-texel photo-transfer weights as grayscale brightness.
- `base.glb` re-packs original mesh paint onto the new UV atlas without photo transfer.
- `input.glb` preserves the initial supplied or generated mesh.
- `input.jpg` and `refined.jpg` render 512x512 previews from the fitted reference camera.
- `report.json` records camera parameters, refinement steps, bake coverage, stage timings, and input-view metrics.

During verification, RefBake reloads `refined.glb`, checks triangle count and embedded texture presence, and renders `input` and `refined` at 512x512 from the estimated camera to record `source_iou` (foreground mask IoU) and `source_mae_8bit` (8-bit RGB mean absolute error inside the reference mask). Those figures serve strictly as an input-view alignment proxy. One photograph observes a single side of an object, so reference-view metrics offer no measure or guarantee of geometric or texture accuracy at novel angles. Evaluation setup and recorded runs live in [docs/evaluation.md](docs/evaluation.md).

## Optional photo-only mode and Apple Vision helper

Omitting `--mesh` lets RefBake generate an initial mesh from one photo via [TripoSR](https://github.com/VAST-AI-Research/TripoSR) before running the same alignment and baking stages. This optional path requires `git`, the `photo` extra, and roughly 1.7 GB of additional downloads fetched into `~/.cache/refbake` (configurable via `REFBAKE_HOME`) with SHA-256 verification.

```bash
pip install -e ".[studio,photo]"
refbake setup --weights
refbake build path/to/photo.png --compare -o photo-result
```

Photo-only mode enables the front-view prior automatically and controls the initial triangle budget via `--faces` (default `18000`). TripoSR neural inference in this repository has been tested on Apple M5.

On macOS 14 or newer with Xcode Command Line Tools (`swiftc`), you can compile the optional Apple Vision foreground helper.

```bash
refbake setup --vision
```

Without that helper, photographs lacking an alpha channel use the built-in border-contrast mask.

## Supported inputs and constraints

- **Mesh input** supports static, self-contained, triangle-based `.glb` files with embedded diffuse textures or vertex colors. Skeletal rigs, animations, Draco compression, and PBR material maps are unsupported.
- **Mesh output** writes a flattened static `.glb` with a fresh UV atlas and one embedded diffuse PNG texture. Baked shading reflects input-photo lighting, and RefBake makes no material fidelity guarantees.
- **Photo input** accepts PNG, JPEG, WEBP, and HEIF (with the `studio` extra) up to 28 MB and 32 million pixels, downscaled to a 2600 px maximum edge.
- **Pose controls** are available on the CLI through `--pose YAW PITCH ROLL PERSPECTIVE`. The Studio web UI has no manual pose controls.
- **Single-view limits** bound what one photograph can resolve. Silhouette warping limits vertex shift to 6.5 percent of frame size, skips meshes whose initial mask IoU is at or below 0.49, and leaves occluded surfaces with base mesh paint. One photograph provides no accuracy guarantee for unseen sides or novel angles.

## Development

Prebuilt frontend assets live inside `refbake/studio`. To rebuild the UI bundle, run the npm install and build commands.

```bash
npm ci && npm run build
```

To run the Python test suite, install the test extra and invoke pytest.

```bash
pip install -e ".[test]"
pytest
```

## Credits and license

- Optional photo-only reconstruction uses [TripoSR](https://github.com/VAST-AI-Research/TripoSR) (weights hosted at [stabilityai/TripoSR](https://huggingface.co/stabilityai/TripoSR)), downloaded on demand by `refbake setup --weights` and excluded from this repository.
- Sample photographs, meshes, and third-party asset attributions appear in [docs/sources.md](docs/sources.md).
- Evaluation methodology and measured input-view proxy figures appear in [docs/evaluation.md](docs/evaluation.md).
- Authored code in this repository is licensed under the MIT License. Bundled third-party sample assets remain subject to the licenses and attributions documented in [docs/sources.md](docs/sources.md), and optional external downloads such as TripoSR follow their own upstream licenses.
