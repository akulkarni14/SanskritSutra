import pytest
import torch
from app.encoder_training import contrastive_loss, unfreeze_last_block


def test_contrastive_pairs_and_gradients():
    vectors = torch.eye(4, requires_grad=True)
    good = contrastive_loss(vectors, torch.eye(4))
    bad = contrastive_loss(vectors, torch.eye(4).roll(1, 0))
    assert good < bad
    bad.backward()
    assert vectors.grad is not None and torch.isfinite(vectors.grad).all()


def test_invalid_batches():
    with pytest.raises(ValueError):
        contrastive_loss(torch.ones(1, 4), torch.ones(1, 4))
    with pytest.raises(ValueError):
        contrastive_loss(torch.eye(4), torch.eye(4), temperature=0)


def test_only_last_block_trainable():
    encoder = torch.nn.Module()
    encoder.layer = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)])
    transformer = torch.nn.Module()
    transformer.encoder = encoder
    wrapper = torch.nn.Module()
    wrapper.auto_model = transformer
    model = torch.nn.ModuleList([wrapper])
    block = unfreeze_last_block(model)
    assert block is encoder.layer[-1]
    assert not any(p.requires_grad for p in encoder.layer[0].parameters())
    assert all(p.requires_grad for p in block.parameters())
