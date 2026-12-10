import pytest
import torch

from xlrag.retrieval import pool_last_hidden_state


def test_bge_m3_dense_pooling_uses_cls_token():
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    pooled = pool_last_hidden_state(hidden, mask, "cls")
    assert torch.equal(pooled, torch.tensor([[1.0, 2.0]]))


def test_e5_pooling_averages_only_unmasked_tokens():
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    pooled = pool_last_hidden_state(hidden, mask, "masked_mean")
    assert torch.equal(pooled, torch.tensor([[2.0, 3.0]]))


def test_unknown_pooling_mode_is_rejected():
    with pytest.raises(ValueError, match="Unsupported pooling mode"):
        pool_last_hidden_state(torch.zeros((1, 1, 2)), torch.ones((1, 1)), "max")
