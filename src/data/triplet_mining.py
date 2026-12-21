"""Distance-based easy, semi-hard and hard triplet mining.

Input:
    embeddings: Tensor [batch, embedding_dim]
    labels: Tensor [batch]

The function enumerates valid anchor-positive-negative index triples from a batch.
It uses squared Euclidean distance for the selection rule. Use the same distance
convention consistently in the loss/evaluation implementation, or document a
deliberate change before training.
"""
import torch


def pairwise_squared_distances(embeddings):
    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [batch, embedding_dim]")
    squared = (embeddings ** 2).sum(dim=1, keepdim=True)
    distances = squared + squared.T - 2.0 * embeddings @ embeddings.T
    return distances.clamp_min(0.0)


def mine_triplets(embeddings, labels, margin, strategy):
    if strategy not in {"easy", "semi-hard", "hard"}:
        raise ValueError("strategy must be easy, semi-hard, or hard")
    if embeddings.ndim != 2 or labels.ndim != 1:
        raise ValueError("Expected embeddings [B,D] and labels [B]")
    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError("Batch size mismatch")
    if margin <= 0:
        raise ValueError("margin must be positive")

    distances = pairwise_squared_distances(embeddings)
    batch_size = labels.shape[0]
    chosen = []

    for anchor in range(batch_size):
        positive_indices = [
            j for j in range(batch_size)
            if j != anchor and labels[j].item() == labels[anchor].item()
        ]
        negative_indices = [
            j for j in range(batch_size)
            if labels[j].item() != labels[anchor].item()
        ]

        for positive in positive_indices:
            d_ap = distances[anchor, positive].item()
            candidates = []
            for negative in negative_indices:
                d_an = distances[anchor, negative].item()
                if strategy == "easy" and d_an >= d_ap + margin:
                    candidates.append((d_an, negative))
                elif strategy == "semi-hard" and d_ap < d_an < d_ap + margin:
                    candidates.append((d_an, negative))
                elif strategy == "hard" and d_an <= d_ap:
                    candidates.append((d_an, negative))

            if candidates:
                if strategy == "easy":
                    # Farthest valid easy negative.
                    selected = max(candidates, key=lambda item: item[0])[1]
                else:
                    # Closest valid negative within the selected category.
                    selected = min(candidates, key=lambda item: item[0])[1]
                chosen.append((anchor, positive, selected))

    if not chosen:
        return torch.empty((0, 3), dtype=torch.long, device=embeddings.device)
    return torch.tensor(chosen, dtype=torch.long, device=embeddings.device)


def classify_triplet(d_ap, d_an, margin):
    """Return the mining category for one anchor-positive-negative distance pair."""
    if d_an <= d_ap:
        return "hard"
    if d_an < d_ap + margin:
        return "semi-hard"
    return "easy"
