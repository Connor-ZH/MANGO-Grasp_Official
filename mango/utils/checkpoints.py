"""Strictly load tensor weights from a Lightning checkpoint or a raw state dict."""
from pathlib import Path

import torch


def load_weights(model, path, prefix):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See README.md for the weights archive.")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload.get("state_dict", payload)
    if set(state) != set(model.state_dict()) and all(k.startswith(prefix) for k in state):
        state = {k[len(prefix):]: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
