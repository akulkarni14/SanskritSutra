"""Small, explicit PyTorch training primitives; no hosted calls."""
import torch
from torch.nn import functional as F


def unfreeze_last_block(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    block = model[0].auto_model.encoder.layer[-1]
    for parameter in block.parameters():
        parameter.requires_grad_(True)
    return block


def contrastive_loss(english, sanskrit, temperature=.05):
    if english.shape != sanskrit.shape or len(english) < 2 or temperature <= 0:
        raise ValueError("Need matching batches of at least two pairs and positive temperature")
    logits = F.normalize(english, dim=1) @ F.normalize(sanskrit, dim=1).T / temperature
    labels = torch.arange(len(english), device=english.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
