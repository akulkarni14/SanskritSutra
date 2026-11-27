import numpy as np
import pytest
import torch
from app.research_extensions import mine_negatives, projection_loss, summarize_seeds


def test_mining_excludes_self_and_near_duplicates():
    x=np.array([[1,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype=np.float32)
    negative=mine_negatives(x,x)
    assert negative[0] not in (0,1) and negative[1] not in (0,1)
    assert all(i!=j for i,j in enumerate(negative))
    assert np.array_equal(negative,mine_negatives(x,x))


def test_mining_cannot_invent_valid_negatives():
    with pytest.raises(ValueError):mine_negatives(np.ones((3,2)),np.ones((3,2)))


def test_hard_loss_masks_batch_duplicates_and_has_gradients():
    q=torch.eye(3,requires_grad=True)
    ids=torch.arange(3)
    baseline=projection_loss(q,q)
    assert torch.allclose(baseline,projection_loss(q,q,q,ids,ids))
    negative=torch.ones((3,3))
    hard=projection_loss(q,q,negative,ids,ids+3)
    assert hard>baseline
    hard.backward()
    assert torch.isfinite(q.grad).all()


def test_sample_standard_deviation():
    result=summarize_seeds([{'metrics':{'mrr':x}} for x in (1,2,3)])
    assert result['mrr']=={'mean':2.,'sample_std':1.}
