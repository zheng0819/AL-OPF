"""Load the AL-OPF layers of a released checkpoint and run a small CPU example."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from alopf import ALOPF


def check(path):
    records = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    record = next((r for r in records.values() if r["sha256"] == digest), None)
    if record is None:
        raise ValueError("File does not match a published nuScenes checkpoint.")

    # The VoxelNeXt training checkpoint includes the optimizer's NumPy scalars.
    stream = io.BytesIO(data)
    if hasattr(torch.serialization, "safe_globals"):
        scalar = np._core.multiarray.scalar if hasattr(np, "_core") else np.core.multiarray.scalar
        allowed = [
            np.dtype,
            type(np.dtype("float64")),
            type(np.dtype("float32")),
            type(np.dtype("int64")),
        ]
        if scalar.__module__ == "numpy.core.multiarray":
            allowed.append(scalar)
        else:
            allowed.append((scalar, "numpy.core.multiarray.scalar"))
        with torch.serialization.safe_globals(allowed):
            checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    else:
        checkpoint = torch.load(stream, map_location="cpu")
    state = checkpoint[record["state"]]
    prefix = record["prefix"]
    weights = {key[len(prefix) :]: val for key, val in state.items() if key.startswith(prefix)}
    dim = record["channels"]
    module = ALOPF(dim).eval()
    module.load_state_dict(weights, strict=True)

    coords = torch.tensor([[0, 3, 0, 0], [0, 1, 0, 0], [0, 2, 0, 1], [0, 3, 1, 1], [1, 1, 0, 0]])
    features = torch.linspace(-1, 1, len(coords) * dim).view(len(coords), dim)
    with torch.no_grad():
        out = module.fuse(features, coords, spatial_shape=(4, 2, 2), batch_size=2)
    if out.shape != features.shape or not torch.isfinite(out).all():
        raise RuntimeError("Unexpected AL-OPF output.")
    print(f"{prefix[:-1]} loaded {len(weights)} entries, output shape {tuple(out.shape)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    check(parser.parse_args().checkpoint)
