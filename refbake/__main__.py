import argparse
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(
        prog="refbake",
        description="Refine mesh geometry and bake visibility-weighted reference textures into GLB models from a single photo.",
    )
    cmd = p.add_subparsers(dest="cmd", required=True)
    build = cmd.add_parser(
        "build", help="Align a photo, refine mesh geometry, and bake textures to GLB"
    )
    build.add_argument("photo", type=Path, help="Path to the reference photo")
    build.add_argument(
        "--mesh",
        type=Path,
        help="Optional input GLB mesh path (generates one with local TripoSR when omitted)",
    )
    build.add_argument(
        "--alpha", type=Path, help="Optional foreground alpha matte image path"
    )
    build.add_argument(
        "--mask",
        choices=["auto", "border", "full"],
        default="auto",
        help="Foreground masking mode (default auto)",
    )
    build.add_argument(
        "--view",
        choices=["front", "auto"],
        default="auto",
        help="Camera alignment search mode, front-biased or automatic (default auto)",
    )
    build.add_argument(
        "--pose",
        nargs=4,
        type=float,
        metavar=("YAW", "PITCH", "ROLL", "PERSPECTIVE"),
        help="Override camera fitting with yaw, pitch, roll in degrees and perspective (0 to 0.7)",
    )
    build.add_argument(
        "--shape",
        type=float,
        default=1.0,
        help="Geometry refinement strength from 0 to 1 (default 1.0)",
    )
    build.add_argument(
        "--detail",
        type=float,
        default=1.0,
        help="Reference texture baking strength from 0 to 1 (default 1.0)",
    )
    build.add_argument(
        "--size",
        type=int,
        default=1024,
        choices=[512, 768, 1024, 1536, 2048],
        help="Output texture atlas resolution in pixels (default 1024)",
    )
    build.add_argument(
        "--faces",
        type=int,
        default=18000,
        help="Maximum face count for generated meshes, 2000 to 150000 (default 18000)",
    )
    build.add_argument(
        "--compare",
        action="store_true",
        help="Also export base, naive, coverage, and input GLB models with reference-view previews",
    )
    build.add_argument(
        "--out",
        "-o",
        type=Path,
        required=True,
        help="New or empty output directory for GLB exports and JSON report",
    )
    ui = cmd.add_parser("studio", help="Start the local RefBake viewer server")
    ui.add_argument(
        "--port",
        type=int,
        default=7861,
        help="Localhost port for the viewer server, 1024 to 65535 (default 7861)",
    )
    setup = cmd.add_parser(
        "setup",
        help="Install optional local TripoSR weights or the macOS foreground helper",
    )
    setup.add_argument(
        "--weights",
        action="store_true",
        help="Download and verify pinned TripoSR weights and runtime files into the local cache",
    )
    setup.add_argument(
        "--vision",
        action="store_true",
        help="Compile the optional macOS 14+ Swift foreground segmentation helper",
    )
    args = p.parse_args()
    if args.cmd == "studio":
        from .serve import main as run

        if not (1024 <= args.port <= 65535):
            p.error("port")
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        run(args.port)
    if args.cmd == "setup":
        from .triposr.prepare import install

        if not (args.weights or args.vision):
            p.error("--weights / --vision")
        install(args.weights, args.vision)
    if args.cmd == "build":
        from .workflow import Options, process

        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            p.error("output_directory_not_empty")
        opts = Options(
            size=args.size,
            shape=args.shape,
            detail=args.detail,
            view=args.view,
            mask=args.mask,
            faces=args.faces,
            compare=args.compare,
            angles=args.pose,
        )
        result = process(
            args.photo,
            args.out,
            glb=args.mesh,
            mask=args.alpha,
            options=opts,
            progress=lambda step: print(step, file=sys.stderr, flush=True),
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
