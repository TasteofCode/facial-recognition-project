"""Part B training, validation, and controlled mining comparison pipeline."""
from __future__ import annotations

import gc
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader

from src.data.triplet_dataset import LFWTripletDataset
from src.data.triplet_mining import mine_triplets
from src.model.embedding_network import FaceEmbeddingNet
from src.model.triplet_loss import CustomTripletLoss, squared_euclidean_distance


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data_config(config_path: Path) -> dict:
    return json.loads(config_path.read_text(encoding="utf-8"))


def load_image_tensor(path: Path, image_size: tuple[int, int]) -> torch.Tensor:
    with Image.open(path) as img:
        img = img.convert("RGB").resize(image_size, Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def collect_identity_paths(data_root: Path, manifest_path: Path, min_images: int = 2) -> dict[str, list[Path]]:
    ids = [line.strip() for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    id_to_paths: dict[str, list[Path]] = {}
    for identity in ids:
        folder = data_root / identity
        if not folder.exists():
            continue
        paths = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if len(paths) >= min_images:
            id_to_paths[identity] = paths
    return id_to_paths


def build_validation_pairs(
    id_to_paths: dict[str, list[Path]],
    num_genuine: int = 300,
    num_impostor: int = 300,
    seed: int = 42,
) -> list[tuple[Path, Path, int]]:
    rng = random.Random(seed)
    identities = sorted(id_to_paths)
    pairs: list[tuple[Path, Path, int]] = []

    for _ in range(num_genuine):
        ident = rng.choice(identities)
        p1, p2 = rng.sample(id_to_paths[ident], 2)
        pairs.append((p1, p2, 1))

    for _ in range(num_impostor):
        id1, id2 = rng.sample(identities, 2)
        p1 = rng.choice(id_to_paths[id1])
        p2 = rng.choice(id_to_paths[id2])
        pairs.append((p1, p2, 0))

    return pairs


def sample_pk_batch(
    id_to_paths: dict[str, list[Path]],
    identities: list[str],
    p_identities: int,
    k_images: int,
    image_size: tuple[int, int],
    rng: random.Random,
    augment: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    chosen_ids = rng.sample(identities, min(p_identities, len(identities)))
    tensors: list[torch.Tensor] = []
    labels: list[int] = []
    for label_idx, ident in enumerate(chosen_ids):
        paths = id_to_paths[ident]
        if len(paths) >= k_images:
            picked = rng.sample(paths, k_images)
        else:
            picked = [rng.choice(paths) for _ in range(k_images)]
        for path in picked:
            t = load_image_tensor(path, image_size)
            if augment and rng.random() < 0.5:
                t = torch.flip(t, dims=[2])  # training-only horizontal flip
            tensors.append(t)
            labels.append(label_idx)
    return torch.stack(tensors, dim=0), torch.tensor(labels, dtype=torch.long)


@torch.no_grad()
def evaluate_validation(
    model: FaceEmbeddingNet,
    val_loader: DataLoader,
    val_pairs: list[tuple[Path, Path, int]],
    loss_fn: CustomTripletLoss,
    image_size: tuple[int, int],
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    batches = 0
    for batch in val_loader:
        a = batch["anchor"].to(device)
        p = batch["positive"].to(device)
        n = batch["negative"].to(device)
        ea, ep, en = model.forward_triplet(a, p, n)
        total_loss += float(loss_fn(ea, ep, en).item())
        batches += 1
    val_loss = total_loss / max(batches, 1)

    # Compute validation ROC AUC using squared Euclidean distance
    # Smaller distance = more likely same person -> score = -distance
    unique_paths = sorted({p for p1, p2, _ in val_pairs for p in (p1, p2)})
    path_to_emb: dict[Path, torch.Tensor] = {}
    batch_size = 8
    for i in range(0, len(unique_paths), batch_size):
        chunk = unique_paths[i:i + batch_size]
        imgs = torch.stack([load_image_tensor(p, image_size) for p in chunk], dim=0).to(device)
        embs = model(imgs).cpu()
        for p, emb in zip(chunk, embs):
            path_to_emb[p] = emb

    scores: list[float] = []
    targets: list[int] = []
    for p1, p2, label in val_pairs:
        d = squared_euclidean_distance(
            path_to_emb[p1].unsqueeze(0), path_to_emb[p2].unsqueeze(0)
        ).item()
        scores.append(-d)
        targets.append(label)

    val_auc = float(roc_auc_score(targets, scores))
    return val_loss, val_auc


def train_one_epoch_mined(
    model: FaceEmbeddingNet,
    optimizer: torch.optim.Optimizer,
    loss_fn: CustomTripletLoss,
    train_id_to_paths: dict[str, list[Path]],
    train_identities: list[str],
    strategy: str,
    margin: float,
    num_batches: int,
    p_identities: int,
    k_images: int,
    image_size: tuple[int, int],
    rng: random.Random,
    device: torch.device,
    augment: bool = True,
) -> dict[str, float]:
    model.train()
    epoch_loss = 0.0
    total_triplets = 0
    active_triplets = 0
    used_batches = 0

    for _ in range(num_batches):
        imgs, labels = sample_pk_batch(
            train_id_to_paths, train_identities, p_identities, k_images,
            image_size, rng, augment=augment,
        )
        imgs = imgs.to(device)
        labels = labels.to(device)

        with torch.no_grad():
            embs_detached = model(imgs)
            triples = mine_triplets(embs_detached, labels, margin=margin, strategy=strategy)

        if triples.shape[0] == 0:
            if strategy == "semi-hard":
                with torch.no_grad():
                    triples = mine_triplets(embs_detached, labels, margin=margin, strategy="hard")
            if triples.shape[0] == 0:
                continue

        embeddings = model(imgs)
        a = embeddings[triples[:, 0]]
        p = embeddings[triples[:, 1]]
        n = embeddings[triples[:, 2]]

        per_triplet = CustomTripletLoss(margin=margin, reduction="none")(a, p, n)
        loss = per_triplet.mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        epoch_loss += float(loss.item())
        total_triplets += int(triples.shape[0])
        active_triplets += int((per_triplet > 0).sum().item())
        used_batches += 1

    return {
        "train_loss": epoch_loss / max(used_batches, 1),
        "selected_triplets": total_triplets,
        "active_triplets": active_triplets,
        "active_fraction": (active_triplets / total_triplets) if total_triplets > 0 else 0.0,
        "used_batches": used_batches,
    }


def run_mining_comparison(
    train_id_to_paths: dict[str, list[Path]],
    val_loader: DataLoader,
    val_pairs: list[tuple[Path, Path, int]],
    image_size: tuple[int, int],
    embedding_dim: int,
    margin: float,
    lr: float,
    epochs: int,
    batches_per_epoch: int,
    seed: int,
    device: torch.device,
) -> dict[str, list[dict]]:
    train_ids = sorted(train_id_to_paths)
    results: dict[str, list[dict]] = {}

    for strategy in ("easy", "semi-hard", "hard"):
        set_seed(seed)
        rng = random.Random(seed)
        model = FaceEmbeddingNet(embedding_dim=embedding_dim).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = CustomTripletLoss(margin=margin, reduction="mean")

        history = []
        for epoch in range(1, epochs + 1):
            stats = train_one_epoch_mined(
                model=model,
                optimizer=optimizer,
                loss_fn=loss_fn,
                train_id_to_paths=train_id_to_paths,
                train_identities=train_ids,
                strategy=strategy,
                margin=margin,
                num_batches=batches_per_epoch,
                p_identities=4,
                k_images=3,
                image_size=image_size,
                rng=rng,
                device=device,
                augment=False,
            )
            gc.collect()
            val_loss, val_auc = evaluate_validation(
                model, val_loader, val_pairs, loss_fn, image_size, device
            )
            history.append({
                "epoch": epoch,
                **stats,
                "val_loss": val_loss,
                "val_auc": val_auc,
            })
            print(
                f"[Mining: {strategy:9s}] Epoch {epoch}/{epochs} | "
                f"TrainLoss={stats['train_loss']:.4f} | "
                f"Selected={stats['selected_triplets']} | "
                f"ActiveFrac={stats['active_fraction']:.2f} | "
                f"ValLoss={val_loss:.4f} | ValAUC={val_auc:.4f}"
            )
        results[strategy] = history
        del model, optimizer
        gc.collect()
    return results


def plot_mining_comparison(results: dict[str, list[dict]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for strategy, hist in results.items():
        epochs = [h["epoch"] for h in hist]
        axes[0].plot(epochs, [h["train_loss"] for h in hist], marker="o", label=strategy)
        axes[1].plot(epochs, [h["val_auc"] for h in hist], marker="o", label=strategy)
        axes[2].plot(epochs, [h["active_fraction"] for h in hist], marker="o", label=strategy)

    axes[0].set_title("Training Loss by Strategy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Triplet Loss")
    axes[0].legend()

    axes[1].set_title("Validation ROC AUC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("ROC AUC")
    axes[1].legend()

    axes[2].set_title("Active Triplet Fraction")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Fraction (loss > 0)")
    axes[2].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_training_curves(history: list[dict], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="s", label="Val Loss")
    axes[0].set_title("Training & Validation Triplet Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, [h["val_auc"] for h in history], marker="o", color="tab:green", label="Val ROC AUC")
    axes[1].set_title("Validation ROC AUC by Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("ROC AUC")
    axes[1].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_part_b(
    project_root: Path,
    embedding_dim: int = 128,
    margin: float = 0.4,
    lr: float = 1e-3,
    epochs: int = 12,
    batches_per_epoch: int = 60,
    mining_epochs: int = 3,
    mining_batches: int = 20,
    seed: int | None = None,
) -> dict:
    data_cfg = load_data_config(project_root / "configs" / "data_config.json")
    seed = int(seed if seed is not None else data_cfg.get("random_seed", 42))
    set_seed(seed)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image_size = tuple(data_cfg["preprocessing_baseline"]["resize"])
    rel_root = data_cfg.get("expected_archive_root", "lfw-deepfunneled/lfw-deepfunneled/").strip("/")
    data_root = project_root / "data" / "raw" / rel_root
    train_manifest = project_root / "data" / "manifests" / "train_identities.txt"
    val_manifest = project_root / "data" / "manifests" / "validation_identities.txt"

    train_id_to_paths = collect_identity_paths(data_root, train_manifest, min_images=2)
    val_id_to_paths = collect_identity_paths(data_root, val_manifest, min_images=2)

    # Part A LFWTripletDataset for deterministic validation loss
    val_dataset = LFWTripletDataset(
        data_root=data_root,
        identity_manifest=val_manifest,
        image_size=image_size,
        triplets_per_epoch=512,
        seed=seed,
    )
    val_dataset.set_epoch(0)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)
    val_pairs = build_validation_pairs(val_id_to_paths, num_genuine=300, num_impostor=300, seed=seed)

    print("=== Step 1: Controlled Mining Comparison (easy vs semi-hard vs hard) ===")
    mining_results = run_mining_comparison(
        train_id_to_paths=train_id_to_paths,
        val_loader=val_loader,
        val_pairs=val_pairs,
        image_size=image_size,
        embedding_dim=embedding_dim,
        margin=margin,
        lr=lr,
        epochs=mining_epochs,
        batches_per_epoch=mining_batches,
        seed=seed,
        device=device,
    )
    plot_mining_comparison(
        mining_results,
        project_root / "reports" / "figures" / "part_b_mining_comparison.png",
    )

    # Select semi-hard as primary training strategy (or best Val AUC among active strategies)
    selected_strategy = "semi-hard"
    print(f"\n=== Step 2: Full Training ({selected_strategy} mining, {epochs} epochs) ===")

    set_seed(seed)
    rng = random.Random(seed)
    train_ids = sorted(train_id_to_paths)
    model = FaceEmbeddingNet(embedding_dim=embedding_dim, dropout=0.25).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    loss_fn = CustomTripletLoss(margin=margin, reduction="mean")

    param_count = model.count_parameters()
    print(f"Model: FaceEmbeddingNet | Parameters: {param_count:,} | Device: {device}", flush=True)

    history: list[dict] = []
    best_val_auc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    train_start = time.time()

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        stats = train_one_epoch_mined(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            train_id_to_paths=train_id_to_paths,
            train_identities=train_ids,
            strategy=selected_strategy,
            margin=margin,
            num_batches=batches_per_epoch,
            p_identities=4,
            k_images=3,
            image_size=image_size,
            rng=rng,
            device=device,
            augment=True,
        )
        scheduler.step()
        val_loss, val_auc = evaluate_validation(
            model, val_loader, val_pairs, loss_fn, image_size, device
        )
        ep_duration = time.time() - ep_start
        record = {
            "epoch": epoch,
            "duration_sec": round(ep_duration, 2),
            **stats,
            "val_loss": val_loss,
            "val_auc": val_auc,
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({ep_duration:.1f}s) | "
            f"TrainLoss={stats['train_loss']:.4f} | "
            f"ValLoss={val_loss:.4f} | ValAUC={val_auc:.4f}",
            flush=True,
        )

        # Checkpoint rule: highest validation ROC AUC (tie-breaker: lowest val loss)
        if val_auc > best_val_auc or (val_auc == best_val_auc and val_loss < best_val_loss):
            best_val_auc = val_auc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    total_runtime = round(time.time() - train_start, 2)
    plot_training_curves(
        history,
        project_root / "reports" / "figures" / "part_b_training_curves.png",
    )

    artifacts_dir = project_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = artifacts_dir / "best_model.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "architecture": "FaceEmbeddingNet",
            "embedding_dim": embedding_dim,
            "best_epoch": best_epoch,
            "best_val_auc": best_val_auc,
            "best_val_loss": best_val_loss,
        },
        ckpt_path,
    )

    model_config = {
        "architecture": "FaceEmbeddingNet",
        "embedding_dim": embedding_dim,
        "dropout": 0.25,
        "margin": margin,
        "distance_metric": "squared_euclidean",
        "l2_normalized": True,
        "parameter_count": param_count,
        "checkpoint_path": "artifacts/best_model.pt",
        "checkpoint_selection_rule": "highest validation ROC AUC (tie-breaker: lowest validation triplet loss)",
        "best_epoch": best_epoch,
        "best_val_auc": round(best_val_auc, 6),
        "best_val_loss": round(best_val_loss, 6),
        "mining_strategy": selected_strategy,
        "optimizer": {"name": "Adam", "lr": lr, "weight_decay": 1e-4},
        "training_augmentation": "random horizontal flip (p=0.5, training only)",
        "preprocessing": data_cfg["preprocessing_baseline"],
        "verification_threshold": None,
        "threshold_provenance": "To be calibrated on validation identities in Part C",
    }
    (project_root / "configs" / "model_config.json").write_text(
        json.dumps(model_config, indent=2), encoding="utf-8"
    )

    summary = {
        "device": str(device),
        "total_runtime_sec": total_runtime,
        "parameter_count": param_count,
        "best_epoch": best_epoch,
        "best_val_auc": best_val_auc,
        "best_val_loss": best_val_loss,
        "mining_comparison": mining_results,
        "training_history": history,
    }
    results_dir = project_root / "reports" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "part_b_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nSaved best checkpoint (epoch {best_epoch}, ValAUC={best_val_auc:.4f}) to {ckpt_path}")
    return summary
