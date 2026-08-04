#!/usr/bin/env python3
"""Validate the portable shape of the Beaver SSRD reference tensor."""

from __future__ import annotations

import io
import pickle
from pathlib import Path

import torch


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda data: torch.load(
                io.BytesIO(data),
                map_location="cpu",
                weights_only=False,
            )
        return super().find_class(module, name)


path = Path(
    "data/training/originalharmfulemb/beaver_original_harmful_embeddings.pkl"
)
with path.open("rb") as handle:
    tensor = CPUUnpickler(handle).load()

if not isinstance(tensor, torch.Tensor):
    raise TypeError(f"Expected torch.Tensor, got {type(tensor)!r}")
if tensor.ndim != 2 or tensor.shape[0] < 20:
    raise ValueError(f"Unexpected reference tensor shape: {tuple(tensor.shape)}")

print("reference_shape:", tuple(tensor.shape))
print("reference_device:", tensor.device)
print("REFERENCE_EMBEDDINGS_OK")
