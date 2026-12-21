"""Unit tests for Part B: FaceEmbeddingNet and CustomTripletLoss."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.model.embedding_network import FaceEmbeddingNet
from src.model.triplet_loss import CustomTripletLoss, squared_euclidean_distance


def test_embedding_shape_and_l2_norm():
    torch.manual_seed(42)
    model = FaceEmbeddingNet(embedding_dim=128)
    model.eval()
    x = torch.rand(4, 3, 128, 128)
    emb = model(x)
    assert emb.shape == (4, 128)
    norms = torch.norm(emb, p=2, dim=1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-5)


def test_shared_weights_across_triplet_branches():
    torch.manual_seed(42)
    model = FaceEmbeddingNet(embedding_dim=64)
    model.eval()
    x = torch.rand(2, 3, 128, 128)
    ea, ep, en = model.forward_triplet(x, x, x)
    assert torch.allclose(ea, ep, atol=1e-6)
    assert torch.allclose(ea, en, atol=1e-6)
    # Confirm single shared parameter set
    param_ids = [id(p) for p in model.parameters()]
    assert len(param_ids) == len(set(param_ids))


def test_custom_triplet_loss_hand_calculated():
    loss_fn = CustomTripletLoss(margin=0.5, reduction="mean")
    # Hand-calculated:
    # Triplet 0 (unsatisfied): a=[0,0], p=[1,0] -> d_ap=1.0; n=[0,1] -> d_an=1.0
    #   L0 = max(0, 1.0 - 1.0 + 0.5) = 0.5
    # Triplet 1 (satisfied):   a=[0,0], p=[0.5,0] -> d_ap=0.25; n=[1,0] -> d_an=1.0
    #   L1 = max(0, 0.25 - 1.0 + 0.5) = max(0, -0.25) = 0.0
    # Mean = (0.5 + 0.0) / 2 = 0.25
    a = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    p = torch.tensor([[1.0, 0.0], [0.5, 0.0]])
    n = torch.tensor([[0.0, 1.0], [1.0, 0.0]])

    d_ap = squared_euclidean_distance(a, p)
    d_an = squared_euclidean_distance(a, n)
    assert torch.allclose(d_ap, torch.tensor([1.0, 0.25]))
    assert torch.allclose(d_an, torch.tensor([1.0, 1.0]))

    per_sample = CustomTripletLoss(margin=0.5, reduction="none")(a, p, n)
    assert torch.allclose(per_sample, torch.tensor([0.5, 0.0]))
    assert torch.isclose(loss_fn(a, p, n), torch.tensor(0.25))


def test_training_step_and_validation_no_update():
    torch.manual_seed(42)
    model = FaceEmbeddingNet(embedding_dim=64)
    loss_fn = CustomTripletLoss(margin=0.4)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    a = torch.rand(4, 3, 128, 128)
    p = torch.rand(4, 3, 128, 128)
    n = torch.rand(4, 3, 128, 128)

    # Training step updates weights
    model.train()
    before_weights = [param.detach().clone() for param in model.parameters()]
    ea, ep, en = model.forward_triplet(a, p, n)
    loss = loss_fn(ea, ep, en)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert any(
        not torch.equal(b, curr.detach())
        for b, curr in zip(before_weights, model.parameters())
    )

    # Validation step does not update weights
    model.eval()
    val_before = [param.detach().clone() for param in model.parameters()]
    with torch.no_grad():
        va, vp, vn = model.forward_triplet(a, p, n)
        _ = loss_fn(va, vp, vn)
    assert all(
        torch.equal(b, curr.detach())
        for b, curr in zip(val_before, model.parameters())
    )


def test_checkpoint_save_and_reload(tmp_path):
    torch.manual_seed(42)
    model = FaceEmbeddingNet(embedding_dim=64)
    model.eval()
    x = torch.rand(2, 3, 128, 128)
    expected = model(x)

    ckpt_path = tmp_path / "test_ckpt.pt"
    torch.save(model.state_dict(), ckpt_path)

    reloaded = FaceEmbeddingNet(embedding_dim=64)
    reloaded.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    reloaded.eval()
    actual = reloaded(x)
    assert torch.allclose(expected, actual, atol=1e-6)
