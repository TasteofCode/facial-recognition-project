"""Small hand-checkable tests for triplet mining."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.data.triplet_mining import classify_triplet, mine_triplets


def test_category_boundaries():
    margin = 0.5
    assert classify_triplet(1.0, 0.8, margin) == "hard"
    assert classify_triplet(1.0, 1.2, margin) == "semi-hard"
    assert classify_triplet(1.0, 1.5, margin) == "easy"


def test_mining_selects_each_category():
    embeddings = torch.tensor([
        [0.0, 0.0], [0.1, 0.0],
        [0.05, 0.0], [0.5, 0.0], [1.0, 0.0],
    ])
    labels = torch.tensor([0, 0, 1, 1, 1])
    expected_negative = {"hard": 2, "semi-hard": 3, "easy": 4}
    for strategy, expected in expected_negative.items():
        triples = mine_triplets(embeddings, labels, margin=0.5, strategy=strategy)
        assert triples.shape[0] > 0
        matching = [
            row.tolist() for row in triples
            if row[0].item() == 0 and row[1].item() == 1
        ]
        assert matching, f"No selected triplet for {strategy}"
        assert matching[0][2] == expected, (strategy, matching[0])


if __name__ == "__main__":
    test_category_boundaries()
    test_mining_selects_each_category()
    print("PASS: mining boundary and strategy-selection tests.")
