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

64 bytes are 1,664× smaller than the raw tile and 1,026× smaller than its lossless (zlib) version
(65,696 B). Standard 10-class classification: raw 97.3%, 64 B 96.3%, 128 B 97.7%.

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
