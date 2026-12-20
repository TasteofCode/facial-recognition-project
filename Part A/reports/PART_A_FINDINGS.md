# Part A Findings — LFW Data Exploration and Triplet Preparation

## 1. Dataset identity
The supplied archive is the LFW DeepFunneled dataset. The archive was inspected directly without modifying the source ZIP.

## 2. Inventory results

| Measure | Verified result |
|---|---:|
| Total images | 13,233 |
| Total identities | 5,749 |
| Image dimensions | 250 × 250 pixels |
| Unreadable images | 0 |
| Single-image identities | 4,069 |
| Identities with at least two images | 1,680 |

All 13,233 image files inspected are JPEG files with 250 × 250 dimensions. No unreadable files were found.

## 3. Identity image-count distribution

| Images per identity | Number of identities |
|---|---:|
| 1 | 4,069 |
| 2 | 779 |
| 3–4 | 478 |
| 5–9 | 265 |
| 10 or more | 158 |
| **Total** | **5,749** |

The distribution is strongly imbalanced. Most identities have very few images, while a small number have many images. The median is one image per identity.

## 4. Triplet eligibility
A valid positive must be a different image of the same identity as the anchor. Consequently, identities with only one image cannot form valid anchor-positive pairs. These 4,069 identities are preserved in the inventory and listed separately; they are not duplicated or used in the triplet manifests.

The 1,680 identities with at least two images are eligible for the initial triplet split.

## 5. Identity-disjoint split

The implementation uses a fixed seed of 42 and stratifies eligible identities by image-count band. The intended ratio is 70% train, 15% validation and 15% test within each band.

| Split | Identities | Images |
|---|---:|---:|
| Training | 1,177 | 5,791 |
| Validation | 253 | 1,841 |
| Testing | 250 | 1,532 |
| **Total eligible** | **1,680** | **9,164** |

The image totals differ from a direct 70/15/15 image split because the split unit is the identity and identities contain different numbers of images. This is intentional. The three identity manifests are mutually exclusive and together contain every eligible identity.

### Stratification counts

| Images per identity | Total identities | Train | Validation | Test |
|---|---:|---:|---:|---:|
| 2 | 779 | 545 | 117 | 117 |
| 3–4 | 478 | 335 | 72 | 71 |
| 5–9 | 265 | 186 | 40 | 39 |
| 10+ | 158 | 111 | 24 | 23 |
| **Total** | **1,680** | **1,177** | **253** | **250** |

The manifest verifier passed:
- train ∩ validation = empty;
- train ∩ test = empty;
- validation ∩ test = empty;
- union of the three splits = all 1,680 eligible identities;
- singleton identities are absent from all three triplet splits.

## 6. Preprocessing baseline

| Setting | Initial implementation |
|---|---|
| Colour | RGB |
| Resize | 128 × 128 |
| Interpolation | Bilinear |
| Tensor layout | CHW |
| Data type | float32 |
| Pixel range | [0, 1] |
| Scaling | divide uint8 values by 255 |
| Channel mean/std | none |
| Part A augmentation | none |

These settings are implementation decisions, not values prescribed by the instructor. They are recorded in `configs/part_a_config.json` and must be reused by validation, testing and the backend unless a documented change is made.

## 7. Triplet generation
The custom Dataset:
1. chooses an anchor identity from the selected split;
2. chooses two different source images from that identity;
3. chooses a different identity;
4. chooses one image from the negative identity;
5. loads all three images using the same preprocessing;
6. returns three tensors and identity/path metadata.

The DataLoader smoke test passed with a batch of four samples. The observed tensor shape was `(4, 3, 128, 128)`, dtype `float32`, and pixel values were in [0, 1]. The test confirmed different anchor/positive file paths and different anchor/negative identities.

## 8. Mining definitions
The implementation uses squared Euclidean distance for triplet selection. For positive distance `d_ap`, negative distance `d_an` and margin `m`:

- Hard: `d_an <= d_ap`
- Semi-hard: `d_ap < d_an < d_ap + m`
- Easy: `d_an >= d_ap + m`

The mining unit test passed and selected a known hard, semi-hard and easy negative in a hand-constructed batch.

**Important limitation:** the actual effect of each mining strategy on learned training behaviour cannot be established before a trainable embedding model exists. Part A provides and unit-tests the mining logic; the controlled training comparison must be measured during Part B and reported as the continuation of this Part A requirement. No training result is claimed here.

## 9. Files produced
- `manifests/all_images.csv`
- `manifests/identity_inventory.csv`
- `manifests/train_identities.txt`
- `manifests/validation_identities.txt`
- `manifests/test_identities.txt`
- `manifests/single_image_identities.txt`
- `configs/part_a_config.json`
- `src/data/triplet_dataset.py`
- `src/data/triplet_mining.py`
- `tests/verify_manifests.py`
- `tests/test_triplet_mining.py`
- `reports/exploration_report.json`
- `reports/figures/images_per_identity.png`
- `reports/figures/identity_count_bands.png`
- `reports/figures/sample_image_grid.png`

## 10. Part A verification status
Data inventory, identity manifests, preprocessing baseline, Dataset/DataLoader smoke test, and mining unit tests have passed in the current environment. The empirical comparison of mining effects on model training remains pending Part B because it requires learned embeddings.
