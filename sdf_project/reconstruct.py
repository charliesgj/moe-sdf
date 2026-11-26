"""Export a saved SDF checkpoint's zero surface in normalized coordinates."""
import argparse
from pathlib import Path

import torch

from .mesh_evaluation import extract_surface
from .models import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New normalized PLY file")
    parser.add_argument("--resolution", type=int, default=128)
    args = parser.parse_args()
    if args.resolution < 16 or args.out.suffix.lower() != ".ply":
        parser.error("Choose a resolution of at least 16 and a .ply output")
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    field = load_model(checkpoint).eval()
    if checkpoint["config"]["model"] == "kernel":
        field = field.freeze()
    mesh, stats = extract_surface(field, args.resolution)
    if mesh is None:
        parser.exit(1, f"No zero surface at resolution {args.resolution}.\n")
    payload = mesh.export(file_type="ply")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as handle:
        handle.write(payload)
    print(f"{args.out} | {len(mesh.vertices)} vertices, {len(mesh.faces)} faces, "
          f"{stats['reconstruction_components']} components, Euler {stats['reconstruction_euler_number']}")


if __name__ == "__main__":
    main()
