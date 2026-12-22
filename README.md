# OrbitQL — the satellite you can query

**Send the answer, not the image.** OrbitQL turns each 640 × 640 m satellite image tile into a
**64-byte embedding** onboard. On the ground, those 64 bytes answer questions that nobody defined
before launch, with the same accuracy as the full image, for **536× less data** than the raw sensor tile.

**[Try the live demo](https://mohieldinsadik.github.io/orbitQL/explorer/)**: type "water" or "industrial area" and see the
answer on real Sentinel-2 passes over the Nile Delta, Alexandria and Ghent. Nothing to install.
[Project page](https://mohieldinsadik.github.io/orbitQL/)

**Status:** working prototype, tested on the ground with public Sentinel-2 images. It has not run on flight
hardware or in orbit yet.

| Unseen questions, Sentinel-2 (EuroSAT, 13 bands) | Bytes per tile | Accuracy (K = 20 examples) |
|---|---:|---:|
| Raw 13-band tile | 106,496 | 97.8% |
| Same tile, lossless (zlib) | 65,696 | 97.8% |
| **OrbitQL payload** | **64** | **97.7%** |
| Classifier frozen onboard | 1 | cannot answer new classes |

Bytes are those of the EuroSAT tile format (13 bands resampled to 10 m, 16 bits). At the sensor's native resolution and 12 bits, a 640 m tile is 34,304 B: 64 bytes are **536×** less, about 180× less than lossless compression.

A progressive layout lets one embedding be sent in pieces: the first 16 bytes stay within 1 point, 32 bytes match the full image ([SPEC.md](SPEC.md) section 5).

The codebook is frozen on 7 land-cover classes, then asked about 3 classes it never saw, averaged over
3 splits. Full results, including what does not work yet, are in [RESULTS.md](RESULTS.md).

Also measured ([RESULTS.md](RESULTS.md) sections 4–8): Landsat (96% of same-sensor) and Sentinel-1 radar (93% of
optical) in the same index; 8-band and 4-band cameras at the level of the 13-band reference; a real 64 km region
over two passes (about 620 MB of raw sensor data → 1.2 MB); and questions typed **in words**, answered from 64-byte fingerprints of an
11 MB encoder (96% of a large vision–language model). Very high resolution imagery needs 128 bytes.

## Why

Earth-observation satellites capture far more than they can downlink: a ground pass lasts minutes,
antenna time is expensive, and most imagery waits in orbit or is never sent. A classifier onboard
saves bandwidth but only answers the questions chosen before launch. OrbitQL keeps the flexibility of
the full image at the size of a classification label.

## What is in this repository

| Path | What |
|---|---|
| [`SPEC.md`](SPEC.md) | OrbitQL Embedding Format v0.1: payload, codebook, record and scene layouts |
| [`orbitql_format.py`](orbitql_format.py) | Reference implementation (numpy only): fit/encode/decode, pack/unpack, search |
| [`benchmark/`](benchmark/) | Onboard benchmark kit: run the encoder on your flight hardware, report latency |
| [`reproduce/`](reproduce/) | Script that reproduces the unseen-questions result from public data |
| [`tests/`](tests/) | Unit tests for the format |

The encoder models (ONNX, int8 11 MB and fp32 45 MB) are attached to the
[latest release](../../releases).

Not in this repository: the cross-satellite alignment and the multi-operator index.

## Quick start

```bash
pip install numpy onnxruntime
# download orbitql_encoder_int8.onnx and sample_tiles.npy from the latest release into benchmark/
python benchmark/benchmark_onboard.py
```

```python
import numpy as np
from orbitql_format import Codebook, pack_record, search

cb = Codebook.fit(ground_features)          # (N, 512) encoder outputs, fitted once on the ground
payload = cb.encode(tile_features)          # onboard: (n, 64) uint8 -> this is what is downlinked
record = pack_record(payload[0], cb.codebook_id, unix_time=1797000000, lat=30.04, lon=31.24)  # 80 bytes
hits = search(cb, payload[0], payload, k=10)  # ground: most similar tiles
```

## For satellite platforms

We are looking for platforms to measure the encoder on real flight hardware. Run
`benchmark/benchmark_onboard.py` with both models and send the printed table, the hardware and runtime
used, and power draw if available, to **mohieldin.sadik@gmail.com**.

## Credits and licence

Code and specification: Apache License 2.0. The encoder is a ResNet-18 with weights from
[SSL4EO-S12](https://github.com/zhu-xlab/SSL4EO-S12) (Wang et al., CC-BY-4.0); evaluation data from
[EuroSAT](https://github.com/phelber/EuroSAT) (Helber et al.). See [NOTICE](NOTICE).
