"""Unit tests for Part C: script separation, frozen config, and GalleryManager."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from src.evaluation.inference_interface import FaceRecognizer
from src.gallery.gallery_manager import GalleryManager


def test_eval_scripts_have_no_training_code():
    root = Path(__file__).resolve().parents[1]
    for rel in ("src/evaluation/test_model.py", "scripts/test_saved_model.py"):
        text = (root / rel).read_text(encoding="utf-8")
        assert "torch.optim" not in text
        assert ".backward(" not in text
        assert "optimizer.step" not in text
        assert "CustomTripletLoss" not in text


def test_model_config_has_frozen_thresholds():
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "configs" / "model_config.json").read_text(encoding="utf-8"))
    assert isinstance(cfg["verification_threshold"], float)
    assert isinstance(cfg["identification_threshold"], float)


def test_gallery_manager_match_unknown_and_persistence(tmp_path):
    gallery = GalleryManager(threshold=0.4)
    e1 = F.normalize(torch.tensor([1.0, 0.0, 0.0]), p=2, dim=0)
    e2 = F.normalize(torch.tensor([0.0, 1.0, 0.0]), p=2, dim=0)
    gallery.enrol("Alice", [e1])
    gallery.enrol("Bob", [e2])

    # Close query -> Alice
    q_alice = F.normalize(torch.tensor([0.98, 0.05, 0.0]), p=2, dim=0)
    res_known = gallery.match(q_alice)
    assert res_known["identity"] == "Alice"
    assert res_known["matched"] is True

    # Far query -> Unknown
    q_unk = F.normalize(torch.tensor([0.0, 0.0, 1.0]), p=2, dim=0)
    res_unk = gallery.match(q_unk)
    assert res_unk["identity"] == "Unknown"
    assert res_unk["matched"] is False

    # Persistence across reload
    save_path = tmp_path / "gallery.json"
    gallery.save(save_path)
    reloaded = GalleryManager.load(save_path)
    assert reloaded.list_identities() == [
        {"identity": "Alice", "sample_count": 1},
        {"identity": "Bob", "sample_count": 1},
    ]
    assert reloaded.match(q_unk)["identity"] == "Unknown"


def test_face_recognizer_loads_bundle():
    root = Path(__file__).resolve().parents[1]
    rec = FaceRecognizer(config_path=root / "configs" / "model_config.json", project_root=root)
    dummy = torch.rand(2, 3, 128, 128)
    embs = rec.embed_tensor(dummy)
    assert embs.shape == (2, 128)
    assert torch.allclose(torch.norm(embs, p=2, dim=1), torch.ones(2), atol=1e-5)
