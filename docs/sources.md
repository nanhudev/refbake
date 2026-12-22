# RefBake Sources and Attributions

RefBake source code is released under the MIT License. This document lists the public domain demo photographs, derived 3D asset provenance, external model references, and software dependencies.

## Demo Source Images

The four gallery demo photographs come from museum open-access collections dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

| Sample | Title | Accession | Museum | License | Links |
| --- | --- | --- | --- | --- | --- |
| `painted` | Casket with Painted Roundels | `1973.90` | The Metropolitan Museum of Art | [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/) | [Object page](https://www.metmuseum.org/art/collection/search/452500), [Image](https://images.metmuseum.org/CRDImages/is/original/sf1973-90s7.jpg), [Open Access](https://www.metmuseum.org/hubs/open-access) |
| `compass` | Compass and Sun Dial | `1916.358` | The Cleveland Museum of Art | [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/) | [Object page](https://www.clevelandart.org/art/1916.358), [Image](https://openaccess-cdn.clevelandart.org/1916.358/1916.358_print.jpg), [Open Access](https://www.clevelandart.org/open-access) |
| `embroidered` | Slipper (one of a pair) | `1947.104.a` | The Cleveland Museum of Art | [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/) | [Object page](https://www.clevelandart.org/art/1947.104.a), [Image](https://openaccess-cdn.clevelandart.org/1947.104.a/1947.104.a_print.jpg), [Open Access](https://www.clevelandart.org/open-access) |
| `blue` | Bottle Vase | `1944.180` | The Cleveland Museum of Art | [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/) | [Object page](https://www.clevelandart.org/art/1944.180), [Image](https://openaccess-cdn.clevelandart.org/1944.180/1944.180_print.jpg), [Open Access](https://www.clevelandart.org/open-access) |

### Derivative 3D Assets

All processed GLB meshes, baked texture atlases, and preview renders in this repository are derivative outputs created by the RefBake project from the photographs listed above. The Metropolitan Museum of Art and The Cleveland Museum of Art have no affiliation with RefBake and do not endorse this project or its generated 3D assets.

## External Model and Reconstruction References

Users who opt into automatic mesh generation download these compatible open-source components directly from upstream.

- [VAST-AI-Research/TripoSR](https://github.com/VAST-AI-Research/TripoSR) (MIT License) for externally downloaded reconstruction code
- [stabilityai/TripoSR](https://huggingface.co/stabilityai/TripoSR) on Hugging Face for pretrained model weights
- Facebook [dino-vitb16](https://huggingface.co/facebook/dino-vitb16) for vision encoder configuration metadata

## Software Dependencies and Viewer Assets

### Processing Pipeline

- [xatlas-python](https://github.com/mworchel/xatlas-python) for UV unwrapping and atlas packing
- [trimesh](https://github.com/mikedh/trimesh) for mesh handling and GLB export
- [OpenCV](https://opencv.org/) for image processing and projection utilities
- [NumPy](https://numpy.org/) for numerical arrays
- [SciPy](https://scipy.org/) for scientific computing and optimization
- Optional Swift helper using [Apple Vision](https://developer.apple.com/documentation/vision) on macOS for local foreground masking

### Viewer and Typography

- [Three.js](https://threejs.org/) for WebGL 3D rendering
- [Lucide](https://lucide.dev/) for interface icons
- [Inter](https://rsms.me/inter/) and [IBM Plex Mono](https://github.com/IBM/plex) for interface typography

Third-party viewer notices live at [../refbake/studio/NOTICES.txt](../refbake/studio/NOTICES.txt).
