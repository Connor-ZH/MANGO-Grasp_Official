"""Shared field prediction for both evaluation datasets."""

from mango.models.network import create_network
from mango.utils.checkpoints import load_weights


def load_predictor(cfg, checkpoint, device):
    network = create_network(cfg, mode="validate").to(device)
    load_weights(network, checkpoint, "network.")
    return network.eval()


def predict_field(network, points, center, rot, scale, normal):
    """Callers choose the gradient context and the lifetime of the returned tensor."""
    return network(points, center, rot, scale, normal)["dist"]
