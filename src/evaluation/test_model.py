"""Part C — Separate, training-free evaluation script for saved artefacts.

This module contains NO optimiser, backpropagation, or training loop.
It loads saved weights/config, calibrates and freezes the threshold on
validation identities, evaluates once on unseen test identities, tests
gallery identification + Unknown rejection, and saves all required plots.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import auc, confusion_matrix, roc_curve
import torch

from src.evaluation.inference_interface import FaceRecognizer
from src.gallery.gallery_manager import GalleryManager
from src.model.triplet_loss import squared_euclidean_distance


def collect_identity_paths(
    data_root: Path, manifest_path: Path, min_images: int = 2
) -> dict[str, list[Path]]:
    ids = [
        line.strip()
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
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


def build_verification_pairs(
    id_to_paths: dict[str, list[Path]],
    num_genuine: int = 500,
    num_impostor: int = 500,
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


@torch.no_grad()
def compute_pair_distances(
    recognizer: FaceRecognizer,
    pairs: list[tuple[Path, Path, int]],
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    unique_paths = sorted({p for p1, p2, _ in pairs for p in (p1, p2)})
    path_to_emb: dict[Path, torch.Tensor] = {}

    for i in range(0, len(unique_paths), batch_size):
        chunk = unique_paths[i:i + batch_size]
        tensors = []
        for p in chunk:
            with Image.open(p) as img:
                tensors.append(recognizer.preprocess_pil(img))
        embs = recognizer.embed_tensor(torch.stack(tensors, dim=0))
        for p, emb in zip(chunk, embs):
            path_to_emb[p] = emb

    distances = []
    labels = []
    for p1, p2, label in pairs:
        d = squared_euclidean_distance(
            path_to_emb[p1].unsqueeze(0), path_to_emb[p2].unsqueeze(0)
        ).item()
        distances.append(d)
        labels.append(label)

    return np.asarray(distances, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def select_validation_threshold(
    distances: np.ndarray, labels: np.ndarray
) -> tuple[float, float]:
    """Select threshold maximising accuracy on balanced validation pairs."""
    candidates = np.quantile(distances, np.linspace(0.05, 0.95, 181))
    best_thr = float(candidates[0])
    best_acc = -1.0
    for thr in candidates:
        preds = (distances <= thr).astype(np.int64)
        acc = float((preds == labels).mean())
        if acc > best_acc:
            best_acc = acc
            best_thr = float(thr)
    return best_thr, best_acc


def save_roc_plot(
    fpr: np.ndarray,
    tpr: np.ndarray,
    roc_auc: float,
    op_fpr: float,
    op_tpr: float,
    threshold: float,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random chance")
    ax.scatter([op_fpr], [op_tpr], color="red", zorder=5, label=f"Frozen threshold = {threshold:.4f}")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Part C — Test Verification ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_distance_histogram(
    distances: np.ndarray, labels: np.ndarray, threshold: float, out_path: Path
) -> None:
    genuine = distances[labels == 1]
    impostor = distances[labels == 0]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(genuine, bins=30, alpha=0.6, label=f"Same person (n={len(genuine)})", color="tab:green")
    ax.hist(impostor, bins=30, alpha=0.6, label=f"Different person (n={len(impostor)})", color="tab:orange")
    ax.axvline(threshold, color="red", linestyle="--", lw=2, label=f"Threshold = {threshold:.4f}")
    ax.set_xlabel("Squared Euclidean Distance")
    ax.set_ylabel("Pair Count")
    ax.set_title("Part C — Genuine vs Impostor Distance Distribution (Test)")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def save_pca_projection(
    recognizer: FaceRecognizer,
    test_id_to_paths: dict[str, list[Path]],
    out_path: Path,
    top_k_identities: int = 8,
    max_per_id: int = 12,
) -> dict:
    # Choose top-K most frequent test identities for a readable 2D PCA plot
    ranked = sorted(test_id_to_paths.items(), key=lambda kv: len(kv[1]), reverse=True)[:top_k_identities]
    embs = []
    names = []
    for ident, paths in ranked:
        for p in paths[:max_per_id]:
            with Image.open(p) as img:
                embs.append(recognizer.embed_pil(img).numpy())
            names.append(ident)

    mat = np.stack(embs, axis=0)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(mat)

    fig, ax = plt.subplots(figsize=(8, 6))
    for ident, _ in ranked:
        idx = [i for i, n in enumerate(names) if n == ident]
        ax.scatter(coords[idx, 0], coords[idx, 1], label=f"{ident} ({len(idx)})", alpha=0.8, s=40)
    ax.set_title(f"PCA 2D Projection of Top-{len(ranked)} Test Identities (n={len(names)} images)")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return {"method": "PCA", "identities_plotted": len(ranked), "samples_plotted": len(names)}


def save_verification_examples(
    pairs: list[tuple[Path, Path, int]],
    distances: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    out_path: Path,
) -> None:
    preds = (distances <= threshold).astype(np.int64)
    correct_idx = [i for i in range(len(pairs)) if preds[i] == labels[i]]
    incorrect_idx = [i for i in range(len(pairs)) if preds[i] != labels[i]]

    chosen = correct_idx[:2] + incorrect_idx[:2]
    if not chosen:
        return

    fig, axes = plt.subplots(len(chosen), 2, figsize=(6, 2.5 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, pair_idx in enumerate(chosen):
        p1, p2, true_lbl = pairs[pair_idx]
        dist = distances[pair_idx]
        pred_lbl = preds[pair_idx]
        status = "CORRECT" if pred_lbl == true_lbl else "INCORRECT"
        lbl_str = "Same" if true_lbl == 1 else "Diff"
        pred_str = "Same" if pred_lbl == 1 else "Diff"

        with Image.open(p1) as img1, Image.open(p2) as img2:
            axes[row_idx, 0].imshow(img1.convert("RGB"))
            axes[row_idx, 1].imshow(img2.convert("RGB"))
        axes[row_idx, 0].set_title(f"{p1.parent.name}", fontsize=8)
        axes[row_idx, 1].set_title(f"{p2.parent.name}", fontsize=8)
        axes[row_idx, 0].set_ylabel(f"{status}\nTrue:{lbl_str} Pred:{pred_str}\nd={dist:.3f}", fontsize=8)
        for col in (0, 1):
            axes[row_idx, col].set_xticks([])
            axes[row_idx, col].set_yticks([])

    fig.suptitle(f"Verification Examples (Threshold = {threshold:.4f})", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_identification_examples(examples: list[dict], out_path: Path) -> None:
    if not examples:
        return
    fig, axes = plt.subplots(1, len(examples), figsize=(3 * len(examples), 3.2))
    if len(examples) == 1:
        axes = [axes]
    for ax, ex in zip(axes, examples):
        with Image.open(ex["path"]) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(
            f"True: {ex['true']}\nPred: {ex['pred']}\nd={ex['distance']:.3f}",
            fontsize=8,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Part C — Gallery Identification & Unknown Examples", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def select_identification_threshold(
    recognizer: FaceRecognizer,
    val_id_to_paths: dict[str, list[Path]],
    seed: int = 42,
    gallery_size: int = 12,
) -> tuple[float, float]:
    """Calibrate open-set gallery rejection threshold on realistic 12-identity validation folds."""
    rng = random.Random(seed)
    val_ids = sorted(val_id_to_paths)
    known_dists: list[float] = []
    unknown_dists: list[float] = []

    for fold in range(3):
        shuffled = list(val_ids)
        rng.shuffle(shuffled)
        n_enrol = min(gallery_size, len(shuffled) // 2)
        enrolled_ids = shuffled[:n_enrol]
        unknown_ids = shuffled[n_enrol:n_enrol * 2]

        gallery = GalleryManager(threshold=float("inf"), distance_metric="squared_euclidean")
        for ident in enrolled_ids:
            with Image.open(val_id_to_paths[ident][0]) as img:
                gallery.enrol(ident, recognizer.embed_pil(img))

        for ident in enrolled_ids:
            with Image.open(val_id_to_paths[ident][1]) as img:
                res = gallery.match(recognizer.embed_pil(img))
                known_dists.append(float(res["distance"]))

        for ident in unknown_ids:
            with Image.open(val_id_to_paths[ident][0]) as img:
                res = gallery.match(recognizer.embed_pil(img))
                unknown_dists.append(float(res["distance"]))

    all_dists = np.asarray(known_dists + unknown_dists, dtype=np.float64)
    candidates = np.quantile(all_dists, np.linspace(0.05, 0.95, 181))
    best_thr = float(candidates[0])
    best_bal_acc = -1.0
    for thr in candidates:
        known_ok = np.mean(np.asarray(known_dists) <= thr) if known_dists else 0.0
        unk_ok = np.mean(np.asarray(unknown_dists) > thr) if unknown_dists else 0.0
        bal_acc = 0.5 * (float(known_ok) + float(unk_ok))
        if bal_acc > best_bal_acc:
            best_bal_acc = bal_acc
            best_thr = float(thr)
    return best_thr, best_bal_acc


def run_part_c(project_root: Path, seed: int | None = None) -> dict:
    data_cfg_path = project_root / "configs" / "data_config.json"
    data_cfg = json.loads(data_cfg_path.read_text(encoding="utf-8")) if data_cfg_path.exists() else {}
    seed = int(seed if seed is not None else data_cfg.get("random_seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    config_path = project_root / "configs" / "model_config.json"
    recognizer = FaceRecognizer(config_path=config_path, project_root=project_root)

    rel_root = data_cfg.get("expected_archive_root", "lfw-deepfunneled/lfw-deepfunneled/").strip("/")
    data_root = project_root / "data" / "raw" / rel_root
    val_manifest = project_root / "data" / "manifests" / "validation_identities.txt"
    test_manifest = project_root / "data" / "manifests" / "test_identities.txt"

    val_id_to_paths = collect_identity_paths(data_root, val_manifest, min_images=2)
    test_id_to_paths = collect_identity_paths(data_root, test_manifest, min_images=2)

    # 1. Calibrate and freeze verification & identification thresholds on validation identities
    val_pairs = build_verification_pairs(val_id_to_paths, num_genuine=500, num_impostor=500, seed=seed)
    val_dists, val_labels = compute_pair_distances(recognizer, val_pairs)
    threshold, val_acc = select_validation_threshold(val_dists, val_labels)
    id_threshold, val_id_bal_acc = select_identification_threshold(recognizer, val_id_to_paths, seed=seed)

    recognizer.config["verification_threshold"] = round(threshold, 6)
    recognizer.config["identification_threshold"] = round(id_threshold, 6)
    recognizer.config["threshold_provenance"] = (
        f"Verification threshold: max accuracy on 1000 balanced validation pairs (seed={seed}, val_acc={val_acc:.4f}). "
        f"Identification threshold: max balanced accuracy on validation open-set gallery (val_bal_acc={val_id_bal_acc:.4f})."
    )
    config_path.write_text(json.dumps(recognizer.config, indent=2), encoding="utf-8")

    # 2. Evaluate once on unseen test identities
    test_pairs = build_verification_pairs(test_id_to_paths, num_genuine=500, num_impostor=500, seed=seed)
    test_dists, test_labels = compute_pair_distances(recognizer, test_pairs)
    test_preds = (test_dists <= threshold).astype(np.int64)
    test_acc = float((test_preds == test_labels).mean())

    fpr, tpr, _ = roc_curve(test_labels, -test_dists)
    roc_auc = float(auc(fpr, tpr))
    cm = confusion_matrix(test_labels, test_preds)
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    op_fpr = fp / max(fp + tn, 1)
    op_tpr = tp / max(tp + fn, 1)

    # 3. Gallery identification & Unknown rejection on held-out test identities
    rng = random.Random(seed)
    test_ids = sorted(test_id_to_paths)
    rng.shuffle(test_ids)
    enrolled_ids = test_ids[:150]
    unknown_ids = test_ids[150:]

    gallery = GalleryManager(threshold=id_threshold, distance_metric="squared_euclidean")
    known_queries: list[tuple[str, Path]] = []
    for ident in enrolled_ids:
        paths = test_id_to_paths[ident]
        ref_path = paths[0]
        query_path = paths[1]  # strictly separate from ref_path
        with Image.open(ref_path) as img:
            gallery.enrol(ident, recognizer.embed_pil(img))
        known_queries.append((ident, query_path))

    unknown_queries: list[tuple[str, Path]] = [
        (ident, test_id_to_paths[ident][0]) for ident in unknown_ids
    ]

    known_correct = 0
    id_examples: list[dict] = []
    for true_id, qpath in known_queries:
        with Image.open(qpath) as img:
            res = gallery.match(recognizer.embed_pil(img))
        if res["identity"] == true_id:
            known_correct += 1
            if len([e for e in id_examples if e["kind"] == "known_correct"]) < 2:
                id_examples.append({"kind": "known_correct", "true": true_id, "pred": res["identity"], "distance": res["distance"], "path": qpath})
        elif len([e for e in id_examples if e["kind"] == "known_miss"]) < 1:
            id_examples.append({"kind": "known_miss", "true": true_id, "pred": res["identity"], "distance": res["distance"], "path": qpath})

    unknown_rejected = 0
    for true_id, qpath in unknown_queries:
        with Image.open(qpath) as img:
            res = gallery.match(recognizer.embed_pil(img))
        if res["identity"] == "Unknown":
            unknown_rejected += 1
            if len([e for e in id_examples if e["kind"] == "unknown_correct"]) < 1:
                id_examples.append({"kind": "unknown_correct", "true": f"Unknown ({true_id})", "pred": res["identity"], "distance": res["distance"], "path": qpath})

    known_acc = known_correct / max(len(known_queries), 1)
    unknown_rej_rate = unknown_rejected / max(len(unknown_queries), 1)
    overall_id_acc = (known_correct + unknown_rejected) / max(len(known_queries) + len(unknown_queries), 1)

    # 4. Save required plots
    figures_dir = project_root / "reports" / "figures"
    save_roc_plot(fpr, tpr, roc_auc, op_fpr, op_tpr, threshold, figures_dir / "part_c_roc_curve.png")
    save_distance_histogram(test_dists, test_labels, threshold, figures_dir / "part_c_distance_histograms.png")
    pca_info = save_pca_projection(recognizer, test_id_to_paths, figures_dir / "part_c_embedding_projection.png")
    save_verification_examples(test_pairs, test_dists, test_labels, threshold, figures_dir / "part_c_verification_examples.png")
    save_identification_examples(id_examples, figures_dir / "part_c_identification_examples.png")

    results = {
        "seed": seed,
        "distance_metric": "squared_euclidean",
        "validation_calibration": {
            "pairs": len(val_pairs),
            "frozen_threshold": round(threshold, 6),
            "validation_accuracy": round(val_acc, 6),
        },
        "test_verification": {
            "pairs": len(test_pairs),
            "genuine_pairs": 500,
            "impostor_pairs": 500,
            "accuracy": round(test_acc, 6),
            "roc_auc": round(roc_auc, 6),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        },
        "test_identification": {
            "representation": "l2_normalized_centroid",
            "identification_threshold": round(id_threshold, 6),
            "enrolled_identities": len(enrolled_ids),
            "known_queries": len(known_queries),
            "unknown_queries": len(unknown_queries),
            "known_identification_accuracy": round(known_acc, 6),
            "unknown_rejection_rate": round(unknown_rej_rate, 6),
            "overall_identification_accuracy": round(overall_id_acc, 6),
        },
        "pca_projection": pca_info,
    }
    results_path = project_root / "reports" / "results" / "part_c_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== Part C Evaluation Complete ===")
    print(f"Frozen Threshold (Val): Verif={threshold:.4f} (Val Acc={val_acc:.4f}) | Ident={id_threshold:.4f} (Val BalAcc={val_id_bal_acc:.4f})")
    print(f"Test Verification:      Acc = {test_acc:.4f} | ROC AUC = {roc_auc:.4f} | CM(TN={tn}, FP={fp}, FN={fn}, TP={tp})")
    print(f"Test Identification:    Known Acc = {known_acc:.4f} | Unknown Rej = {unknown_rej_rate:.4f} | Overall = {overall_id_acc:.4f}")
    return results
