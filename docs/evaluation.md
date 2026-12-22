# Evaluation

This document summarizes measured results for RefBake across four checks covering shipped gallery input-view alignment, controlled synthetic held-out views, real museum photograph pairs, and GLB plus geometry safety validation. Every benchmark compares RefBake's own pipeline outputs (`input`, `base`, `naive`, and `refined`) under shared cameras and masks, with no claim to beat external 3D generation or reconstruction models. Full raw benchmark logs sit alongside this document in [synthetic.json](synthetic.json) and [museum.json](museum.json).

## Metrics and Candidate Stages

Both held-out evaluations score four GLB stages generated under identical settings. `input` is the unmodified starting mesh, `base` is the rewrapped mesh, `naive` is the naive baseline variant exported under `compare=True`, and `refined` is the full RefBake output.

Every candidate is rendered at `512x512` using RefBake's own `camera_preview` renderer, matching the pipeline renderer. Two metrics are reported for each view.

- **MAE (8-bit)** is the mean absolute per-channel RGB difference on a 0 to 255 scale, averaged over the ground-truth foreground mask. Lower values are better. Pixels inside the reference foreground mask where a candidate misses the silhouette are included in this average.
- **Silhouette IoU** is the intersection-over-union between the rendered candidate mask and the reference foreground mask at `512x512`. Higher values are better.

## Gallery Samples (Input View)

The four shipped gallery samples (`blue`, `compass`, `embroidered`, and `painted`) each include a `report.json` under `refbake/studio/samples/<name>/report.json` scored at `512x512` from the reference input view. These numbers measure alignment to the input image itself, leaving unseen angles to the synthetic and real-photo benchmarks below.

| Sample | Input IoU | Refined IoU | Input MAE (8-bit) | Refined MAE (8-bit) |
| --- | --- | --- | --- | --- |
| `blue` | 0.9613 | 0.9895 | 46.63 | 4.09 |
| `compass` | 0.9825 | 0.9963 | 41.12 | 6.36 |
| `embroidered` | 0.9834 | 0.9946 | 21.13 | 4.12 |
| `painted` | 0.9737 | 0.9934 | 32.25 | 5.48 |
| Mean (4 samples) | 0.9752 | 0.9934 | 35.28 | 5.01 |

## Synthetic Held-Out Views (5 Shapes x 7 Unseen Angles)

The controlled synthetic benchmark evaluates 5 textured solids across 8 fixed yaw angles (`0`, `-30`, `30`, `-60`, `60`, `-120`, `120`, and `180` degrees), giving 1 source view (`0` degrees along `+Z`) and 7 held-out angles per shape (35 held-out renders in total). Ground-truth targets are rendered with unlit orthographic cameras fixed in world coordinates using a single bounding-sphere crop shared across every yaw angle and candidate. Each rough starting mesh is constructed from the ground-truth solid with a known XY perturbation and texture blur.

Only the `1024x1024` `+Z` source image and the perturbed rough mesh enter `process` (`size=768`, `view="front"`, `compare=True`). Every candidate (`input`, `base`, `naive`, and `refined`) is rendered at `512x512` with the same `camera_preview` evaluation renderer used in the pipeline. Raw per-shape and per-angle scores live in [synthetic.json](synthetic.json).

### Mean 8-Bit RGB MAE (Lower Is Better)

| View Group | Yaw Angles (deg) | `input` | `base` | `naive` | `refined` |
| --- | --- | --- | --- | --- | --- |
| `source` | 0 | 42.63 | 42.64 | 28.16 | 28.34 |
| `oblique` | -30, 30, -60, 60 | 40.95 | 40.97 | 37.74 | 32.43 |
| `reverse` | -120, 120, 180 | 39.82 | 39.84 | 63.79 | 36.49 |
| `back` | 180 | 41.06 | 41.07 | 69.02 | 37.17 |
| `held_out` | all 7 unseen angles | 40.46 | 40.48 | 48.90 | 34.17 |

### Mean Silhouette IoU (Higher Is Better)

| View Group | Yaw Angles (deg) | `input` | `base` | `naive` | `refined` |
| --- | --- | --- | --- | --- | --- |
| `source` | 0 | 0.9602 | 0.9602 | 0.9815 | 0.9815 |
| `oblique` | -30, 30, -60, 60 | 0.9626 | 0.9626 | 0.9776 | 0.9776 |
| `reverse` | -120, 120, 180 | 0.9648 | 0.9648 | 0.9784 | 0.9784 |
| `back` | 180 | 0.9602 | 0.9602 | 0.9815 | 0.9815 |
| `held_out` | all 7 unseen angles | 0.9635 | 0.9635 | 0.9779 | 0.9779 |

Across the 7 held-out angles, `refined` lowers mean 8-bit MAE from `40.46` (`input`) and `40.48` (`base`) to `34.17`, and raises mean silhouette IoU from `0.9635` to `0.9779`. `naive` achieves `28.16` MAE at the `0` degree source view and rises to `63.79` on `reverse` views and `69.02` on the `180` degree `back` view, giving a held-out mean MAE of `48.90`. Because ground truth is unlit, orthographic, and rendered with the same renderer as the pipeline, these scores isolate refinement behavior under controlled synthetic conditions.

## Real Museum Photograph Pairs (4 Pairs Across 3 Objects)

The real-photograph check evaluates 4 pairs spanning 3 CC0 museum objects defined in [../bench/pairs.json](../bench/pairs.json), referencing 7 SHA-256-checked CC0 JPEGs listed in [../bench/sources.json](../bench/sources.json). The three objects are a casket (`met-452500`, two pairs covering azimuth and elevation changes), a saddle (`cma-96103`, azimuth change), and an oxhorn (`cma-101636`, azimuth change).

The target photograph is never used during reconstruction or refinement. For scoring, `bench/photographs.py` computes a foreground matte on the target photograph, crops it into a `512x512` frame, and fits one approximate test camera to the original unmodified low-quality `input` mesh. All four candidate meshes (`input`, `base`, `naive`, and `refined`) are rendered from that single fixed camera at `512x512` using `camera_preview` with no per-candidate camera refitting. All four pairs use uncalibrated studio cameras (`camera_calibrated` is `false`), and lighting, reflections, and exposure differ between the input and target photographs. Complete per-pair records across all four candidates live in [museum.json](museum.json).

### Mean Across All 4 Pairs

| Candidate | Mean MAE (8-bit) | Mean Silhouette IoU |
| --- | --- | --- |
| `input` | 48.31 | 0.8952 |
| `base` | 48.27 | 0.8952 |
| `naive` | 52.36 | 0.8961 |
| `refined` | 48.12 | 0.8961 |

### Per-Pair Results (`input` and `refined`)

| Pair ID | Object | View Change | Est. Separation (deg) | Input IoU | Refined IoU | Input MAE (8-bit) | Refined MAE (8-bit) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `met-452500-azimuth` | `met-452500` (casket) | `front_left` to `front` | 35 | 0.8885 | 0.8910 | 53.17 | 52.75 |
| `met-452500-elevation` | `met-452500` (casket) | `front` to `high_front` | 39 | 0.9397 | 0.9438 | 51.37 | 51.65 |
| `cma-96103-azimuth` | `cma-96103` (saddle) | `oblique` to `front` | 40 | 0.8245 | 0.8275 | 42.54 | 40.77 |
| `cma-101636-azimuth` | `cma-101636` (oxhorn) | `front` to `front_left` | 18 | 0.9279 | 0.9220 | 46.16 | 47.29 |

Across the four real pairs, two pairs show lower MAE after refinement (`met-452500-azimuth` at `53.17` to `52.75`, and `cma-96103-azimuth` at `42.54` to `40.77`) and two pairs show higher MAE (`met-452500-elevation` at `51.37` to `51.65`, and `cma-101636-azimuth` at `46.16` to `47.29`). Mean MAE across the four pairs stays nearly flat from `48.31` (`input`) to `48.12` (`refined`), with `base` at `48.27` and `naive` at `52.36`. Mean silhouette IoU moves from `0.8952` (`input` and `base`) to `0.8961` (`naive` and `refined`), with three pairs rising slightly and `cma-101636-azimuth` dropping from `0.9279` to `0.9220`. Uncalibrated camera geometry, approximate camera fitting on the unmodified starting mesh, and viewpoint lighting shifts account for a large share of pixel error on these real pairs.

## Export Validation and Geometry Guard

Six initial objects (`blue`, `compass`, `embroidered`, `golden`, `lion`, and `painted`) were validated across all 5 exported GLB stages each (raw `input`, rewrapped `base`, `naive`, `coverage`, and `refined`), totaling 30 GLB files. All 30 GLBs reimported cleanly in Blender 5.4 Alpha, and all 30 passed Khronos glTF Validator `2.0.0-dev.3.10` with zero errors and zero warnings. Four of those six validated objects ship in the repository gallery (`blue`, `compass`, `embroidered`, and `painted`).

RefBake applies a conservative geometry guard that reduces vertex displacement whenever proposed motion would cause triangle foldovers or introduce new strict triangle crossings. Across the six validated objects, `compass` contained 3 pre-existing strict crossings in its starting mesh, and 0 new strict crossings were added across all six objects. This guard protects against newly introduced foldovers and crossings during displacement, and it makes no claim of repairing pre-existing input crossings or producing watertight meshes.

## Reproduction

### Synthetic Held-Out Benchmark

Run these commands from the repository root.

```bash
pip install -e ".[studio,test]"
python bench/evaluate.py --out benchmark-output --images
```

This writes per-shape renders, comparison strips, and `benchmark-output/summary.json`, matching the schema stored in [synthetic.json](synthetic.json).

### Real Museum Photograph Benchmark

Run these commands from the repository root.

```bash
pip install -e ".[studio,photo]"
refbake setup --weights --vision
python bench/photographs.py --download --out photo-output
```

The `--download` flag downloads and SHA-256 verifies the 7 CC0 JPEGs listed in [../bench/sources.json](../bench/sources.json), evaluates the 4 pairs in [../bench/pairs.json](../bench/pairs.json), and writes `photo-output/summary.json` along with per-pair `comparison.jpg` strips matching [museum.json](museum.json).

### Platform Notes

Reference benchmarks ran on Apple M5 hardware. The `--vision` flag in `refbake setup` requires macOS 14 or newer with the Swift toolchain available. On real museum photographs, matcher variation across machines and environments can cause small run-to-run score differences.
