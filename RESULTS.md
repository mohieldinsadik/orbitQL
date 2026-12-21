# Results

Measured December 2026. Every test had its pass rule written before it ran. "Reproducible here" means
the code in this repository regenerates the number from public data.

## 1. Questions unknown at launch — reproducible here

EuroSAT multispectral (real Sentinel-2 L1C, 13 bands, 64 × 64 px), 6,000 tiles. The codebook is fitted
on 7 classes and frozen; the 3 other classes are asked on the ground with K labelled examples each.
Mean of 3 splits. Run: `python reproduce/unseen_questions.py`.

| Representation | Bytes | K = 20 | K = 100 |
|---|---:|---:|---:|
| Raw 13 bands | 106,496 | 97.8% | 98.8% |
| **OrbitQL 64 B** | **64** | **97.7%** | — |
| **OrbitQL 128 B** | **128** | — | **99.1%** |

64 bytes are 1,664× smaller than this resampled tile and 1,026× smaller than its lossless (zlib) version
(65,696 B). At the sensor's native resolution and 12 bits, a 640 m tile is 34,304 B: 64 bytes are **536×** smaller,
about 180× smaller than lossless compression (2–3:1). Standard 10-class classification: raw 97.3%, 64 B 96.3%, 128 B 97.7%.

The published figures came from the original script, which used scikit-learn's approximate (randomized)
PCA; `orbitql_format.Codebook` uses an exact SVD, so a rerun may differ by a few tenths of a point.

## 1b. Smaller payloads — measured, script not yet in this repository

Same protocol as section 1, other ways to code a tile. Rule written before the test: keep the smallest size
within 1 point of the full data at K = 20.

| Coding | Bytes | × less than raw tile | K = 20 | Gap |
|---|---:|---:|---:|---:|
| Full data (reference in this run) | 106,496 | 1 | 98.1% | — |
| PCA + 8 bits (the v0.1 format) | 64 | 1,664 | 98.1% | 0.0 pt |
| **Product quantization** | **16** | **6,656** | **97.9%** | **−0.2 pt** |
| Product quantization | 8 | 13,312 | 96.5% | −1.6 pt |
| Binary code | 8 | 13,312 | 95.8% | −2.2 pt |
| Product quantization | 1 | 106,496 | 76.2% | −21.9 pt |

*About the ratios: "raw tile" here is the EuroSAT format, with all 13 bands resampled to 10 m and stored on 16 bits (106,496 B). At the sensor's native resolution (10, 20 and 60 m bands) and 12 bits, a 640 m tile is 34,304 B, so 64 bytes are **536×** less than the raw sensor data and about 180× less than its lossless compression (2–3:1). Divide the ratios in these tables by 3.1 to get native-sensor figures.*

16 bytes pass the rule; 8 bytes do not. The 64-byte format stays the v0.1 standard because the onboard and
cross-satellite results below were measured at 64 bytes.

## 1c. Progressive payload — measured, script not yet in this repository

Same protocol. One 64-byte embedding coded bit-plane by bit-plane (see SPEC.md section 5); accuracy when
only the first bytes are kept. Rule written before the test: 16-byte prefix within 1 point and 64 bytes
within 0.5 point of the full data at K = 20.

| Prefix kept | × less than raw tile | K = 20 | Gap |
|---:|---:|---:|---:|
| 8 B | 13,312 | 95.8% | −2.2 pt |
| 16 B | 6,656 | 97.2% | −0.9 pt |
| 32 B | 3,328 | 98.1% | +0.1 pt |
| 64 B | 1,664 | 98.0% | 0.0 pt |

Passes, narrowly at 16 bytes. Truncating plain PCA instead gives −2.4 pt at 16 bytes; a 128-dimension
bit-plane variant gives −1.2 pt at 16 bytes and +0.5 pt at 128 bytes.

## 2. Onboard cost — reproducible here (benchmark kit)

ResNet-18, 64 × 64 × 13 input, 0.18 billion multiply-adds per tile. Desktop CPU, onnxruntime, batch 32.

| Model | Size | Time per tile | Sentinel-2 scene (29,241 tiles) | Unseen questions, 64 B |
|---|---:|---:|---:|---:|
| fp32 | 44.8 MB | 5.43 ms | 159 s | 97.9% |
| int8 (static, per-channel) | 11.3 MB | 1.85 ms | 54 s | 97.1% |

Cosine similarity between fp32 and int8 embeddings: 0.988. Flight-hardware numbers: pending partners.

## 3. Small objects — measured, not reproducible here

NWPU VHR-10 (0.5–2 m imagery), 128 × 128 px patches, codebook fitted on patches with no objects.
Average precision for "does this patch contain the object", 128-byte payload:

| Storage tank | Airplane | Harbour | Ship | Vehicle | Bridge |
|---:|---:|---:|---:|---:|---:|
| 0.95 | 0.86 | 0.74 | 0.67 | 0.66 | 0.19 |

Finds which patch holds an object, not its exact position or count. Bridges fail with this generic encoder.

## 4. Across satellites (Landsat 8/9 ↔ Sentinel-2) — measured, method not public

6,027 real same-day tile pairs from 80 regions; alignment learned on 56 regions, tested on 24 regions
never seen. Pass rule: cross-sensor accuracy ≥ 90% of same-sensor accuracy at 64 bytes.

- 64 B: 60.8% cross-sensor vs 63.3% same-sensor → **96%, pass**.
- Same exact place retrieved first 26% of the time among 1,757 candidates (chance 0.06%).
- A first attempt with far fewer regions failed; diversity of training regions is what made it work.

## 5. Radar (Sentinel-1 ↔ Sentinel-2) — measured, method not public

Pass rule: radar-to-optical accuracy ≥ 90% of the optical reference at 64 bytes, on regions never used.

- **Second test: 93%, pass.** Alignment learned on 54 regions (4,472 real pairs), tested on 36 regions never used
  in any OrbitQL test (2,964 pairs): 65.2% radar-to-optical vs 70.1% optical-to-optical at 64 B. A classifier
  trained on radar alone reaches 60.3%.
- First test: 77%, below the rule (38 training regions, 16 test regions).
- Limit: finding the exact same place from a radar tile is still weak (0.6%, chance 0.03%). Radar works for
  searching types of land cover, not yet for matching a specific place.

## 6. Fewer spectral bands (8 and 4 bands) — measured, method not public

Many hosted payload cameras have fewer bands than Sentinel-2. A student encoder of the same size (ResNet-18,
11 MB) learns to reproduce the 13-band fingerprint from 8 bands (B2–B8A) or 4 bands (blue, green, red, NIR).
Trained on unlabelled tiles only (real Sentinel-2 tiles and EuroSAT tiles outside the test set; never the 2,500
test tiles). Pass rule: format loses ≤ 1 point at 64 B, and 8 bands ≥ 97% / 4 bands ≥ 95% of the 13-band reference.

| Encoder (11 MB) | 64 B, K = 20 | vs 13-band reference |
|---|---:|---:|
| 13-band reference | 97.7% | 100% |
| 8-band student | 98.1% | 102% |
| 4-band student | 98.0% | 102% |

**Pass.** The small gains over the reference are within measurement noise (±1–2 points at K = 20): read them as
"same level", not "better". Bands are simulated from Sentinel-2; a real camera still needs to be checked.
A first attempt (unstable training, atmospherically corrected training data only) missed the 8-band threshold by
0.3 points.

## 7. A real region, two passes — measured, interactive demo

One 64 × 64 km Sentinel-2 region (western Nile Delta), passes of 29 July 2025 and 25 January 2026. A 640 m
window every 320 m: ~36,000 fingerprints per pass, 7.6 GB of 13-band imagery → 4.6 MB at 64 B (overlapping windows, bands resampled to 10 m). Counting one fingerprint per
non-overlapping 640 m tile, the two passes are about 1.2 MB, against about 620 MB of raw sensor data. Codebook fitted
on EuroSAT only, never on this region. Questions defined on the ground with 30 examples and 10 counter-examples,
checked against ESA WorldCover on windows that are at least 80% one land-cover type:

| Question | Found | Answers correct |
|---|---:|---:|
| Farmland | 83% | 93% |
| Open desert | 94% | 97% |
| Towns and villages | 100% | 63% |

Limits: towns are over-detected around villages; orchards could not be separated from farmland (18% correct),
even with two seasons, so that question is not offered. Mixed 640 m windows lower all scores.

## 8. Asking in words — measured, method not public

Can a question typed in words be answered from the fingerprints? Text–image models are used on the ground only.
Same protocol as section 1: codebook (and any mapping) fitted on 7 seen classes, words typed for the 3 hidden
classes, choosing among 10 descriptions (chance 10%). Pass rule: ≥ 90% of the model's own score on the full image.

| Sentinel-2, 10 m (EuroSAT) | Words, hidden classes | vs full model |
|---|---:|---:|
| Llama3-MS-CLIP on the full image (ViT-B/16, ~85 M parameters) | 56.5% | 100% |
| Llama3-MS-CLIP fingerprint at 64 B | 57.0% | 101% |
| **OrbitQL student (ResNet-18, 11 MB) at 64 B** | **54.1%** | **96%, pass** |
| Earlier route: 13-band encoder + learned mapping to RemoteCLIP | 21.5% | 64%, fail |

The 11 MB student learns to reproduce Llama3-MS-CLIP fingerprints from unlabelled tiles (never the test tiles).
Absolute accuracy from words alone is moderate: words are a starting point, examples refine the answer.

| Very high resolution, 0.3 m (UC Merced, 21 classes, RemoteCLIP) | Words, hidden classes | vs full model |
|---|---:|---:|
| Full image | 91.5% | 100% |
| 64 B | 68.2% | 75% |
| **128 B** | **86.8%** | **95%, pass** |
| 256 B | 89.7% | 98% |

Recommended payload: **64 B at 10 m, 128 B for very high resolution imagery.** Not yet tested: words with an
8-band student. Llama3-MS-CLIP (IBM Research) licence terms must be checked before commercial use.
