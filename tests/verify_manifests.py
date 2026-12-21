"""Verify the identity manifests and dataset inventory."""
from pathlib import Path
import csv


def read_ids(path):
    return {x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()}


def test_manifests_disjoint_and_complete():
    root = Path(__file__).resolve().parents[1]
    manifest_dir = root / "data" / "manifests"
    train = read_ids(manifest_dir / "train_identities.txt")
    val = read_ids(manifest_dir / "validation_identities.txt")
    test = read_ids(manifest_dir / "test_identities.txt")
    singleton = read_ids(manifest_dir / "single_image_identities.txt")

    assert not (train & val), "Train/validation identity overlap"
    assert not (train & test), "Train/test identity overlap"
    assert not (val & test), "Validation/test identity overlap"
    assert not (singleton & (train | val | test)), "Singleton identity entered triplet split"

    with (manifest_dir / "identity_inventory.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    eligible = {r["identity"] for r in rows if r["triplet_eligible"] == "True"}
    assert train | val | test == eligible, "Eligible identities missing or duplicated across splits"

    print("PASS: identity manifests are mutually exclusive.")
    print(f"Train: {len(train)} | Validation: {len(val)} | Test: {len(test)}")
    print(f"Singleton identities excluded from triplet splits: {len(singleton)}")


if __name__ == "__main__":
    test_manifests_disjoint_and_complete()
