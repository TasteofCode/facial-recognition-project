# Part A — LFW Data Exploration and Triplet Preparation

## Verified archive facts
- Images: 13,233
- Identities: 5,749
- Image dimensions: {(250, 250): 13233}
- Unreadable images: 0
- Single-image identities: 4,069
- Triplet-eligible identities (at least two images): 1,680

## Split policy
Only identities with at least two distinct source images enter the triplet train/validation/test manifests. Identity splitting is stratified by image-count bands and uses seed 42. The split is 70%/15%/15% within each band. The exact split lists and counts are in `manifests/`.

Single-image identities are retained in the inventory and separately listed; they are not duplicated to create positive pairs.

## Expected extracted data root
Extract the uploaded archive so this folder exists:
`data/raw/lfw-deepfunneled/lfw-deepfunneled/`

Pass the inner `lfw-deepfunneled` folder as `data_root` to `LFWTripletDataset`.

## Preprocessing baseline
- RGB
- Resize to 128 × 128 using bilinear interpolation
- Convert to float32 CHW tensor
- Scale pixels to [0, 1]
- No channel mean/std normalisation
- No augmentation in the Part A baseline

These are implementation choices, not requirements specified by the instructor. They must remain consistent downstream unless changed through the decision log and revalidated.

## Run manifest verification
From this folder:
`python tests/verify_manifests.py`

## Mining unit test
Requires PyTorch:
`python tests/test_triplet_mining.py`

## Dataset use
```python
from torch.utils.data import DataLoader
from src.data.triplet_dataset import LFWTripletDataset

dataset = LFWTripletDataset(
    data_root="data/raw/lfw-deepfunneled/lfw-deepfunneled",
    identity_manifest="manifests/train_identities.txt",
    image_size=(128, 128),
    seed=42
)
loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
dataset.set_epoch(0)
batch = next(iter(loader))
```

Call `dataset.set_epoch(epoch)` before creating each epoch iterator so the sampled triplets change reproducibly across epochs.

## Additional verification
Run the full-path Dataset/DataLoader smoke test after extracting the dataset:
`python tests/test_triplet_dataset.py --data-root data/raw/lfw-deepfunneled/lfw-deepfunneled`

The measured findings are documented in `reports/PART_A_FINDINGS.md`.

## Mining note
The three mining categories are implemented against squared Euclidean distances. Easy, semi-hard and hard mining can only be compared meaningfully once embeddings exist. Part A includes the definitions and selection code; the empirical effect on learned training is measured in Part B. Do not invent training results at this stage.
