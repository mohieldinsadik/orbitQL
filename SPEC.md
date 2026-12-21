# OrbitQL Embedding Format — v0.1 (draft)

Status: draft for discussion with platform partners. All multi-byte fields are little-endian.

## 1. Payload

A tile is a square image chip, 64 × 64 pixels for Sentinel-2 at 10 m (640 × 640 m).
The **payload** is 64 unsigned bytes `q[0..63]` describing that tile.

```
x  = encoder(tile)                     # D floats, D = 512 for the reference encoder
z  = W · (x − mu)                      # 64 floats
q  = clip(round((z − lo) / s), 0, 255) # 64 uint8  = payload
z' = q · s + lo                        # ground-side reconstruction used for search and probes
```

Similarity between tiles is the cosine similarity of `z'`. New questions are answered on the ground by
fitting a lightweight model (e.g. logistic regression) on `z'` from a few labelled tiles.

## 2. Codebook

A codebook fixes everything needed to produce and read a payload:

| Field | Type | Meaning |
|---|---|---|
| `codebook_id` | uint16 | Identifier carried in every record |
| encoder | ONNX file | Model and input convention (bands, scaling, tile size) |
| `mu` | float32[D] | Mean of encoder outputs |
| `W` | float32[64 × D] | Projection rows (principal directions) |
| `lo`, `s` | float32[64] | Per-dimension offset and step of the 8-bit quantiser |

A codebook is fitted once on the ground, uploaded with the encoder (about 11 MB int8 + 130 kB) and
never changes. A new model means a new `codebook_id`; payloads of different ids are never mixed
without an alignment.

Reference encoder input: float32 `(batch, 13, 64, 64)`, Sentinel-2 L1C bands
`B1 B2 B3 B4 B5 B6 B7 B8 B8A B9 B10 B11 B12`, digital numbers divided by 10,000.

## 3. Standalone record — 80 bytes

| Offset | Size | Field | Type | Notes |
|---:|---:|---|---|---|
| 0 | 1 | `version` | uint8 | 1 |
| 1 | 1 | `flags` | uint8 | bit 0: cloudy tile; others reserved (0) |
| 2 | 2 | `codebook_id` | uint16 | |
| 4 | 4 | `time` | uint32 | Unix seconds (UTC) of acquisition |
| 8 | 4 | `lat` | int32 | Tile centre latitude × 10⁷ |
| 12 | 4 | `lon` | int32 | Tile centre longitude × 10⁷ |
| 16 | 64 | `payload` | uint8[64] | Section 1 |

## 4. Scene batch — 28 + 66·n bytes

For a whole scene, geolocation is sent once and each tile carries only its index in the grid.

| Offset | Size | Field | Type | Notes |
|---:|---:|---|---|---|
| 0 | 1 | `version` | uint8 | 1 |
| 1 | 1 | `flags` | uint8 | reserved (0) |
| 2 | 2 | `codebook_id` | uint16 | |
| 4 | 4 | `time` | uint32 | Unix seconds (UTC) |
| 8 | 4 | `lat0` | int32 | Centre of tile 0, latitude × 10⁷ |
| 12 | 4 | `lon0` | int32 | Centre of tile 0, longitude × 10⁷ |
| 16 | 4 | `dlat` | int32 | Latitude step per row × 10⁹ |
| 20 | 4 | `dlon` | int32 | Longitude step per column × 10⁹ |
| 24 | 2 | `cols` | uint16 | Tiles per row |
| 26 | 2 | `n` | uint16 | Number of tiles that follow |
| 28 | 66·n | tiles | {uint16 index, uint8[64] payload} | Tile k is at row k div `cols`, column k mod `cols` |

A full Sentinel-2 granule (110 × 110 km, 171 × 171 tiles = 29,241) is about **1.9 MB** as a scene batch,
against about 1.0 GB of raw sensor data at native resolution and 12 bits (3.1 GB if all 13 bands are resampled to 10 m). Tiles can be omitted (clouds, sea, no interest).

## 5. Progressive payload — v0.2 draft (measured)

One 64-byte embedding, sent in pieces: a few bytes for every tile of a scene, the rest only where it is
needed. Any prefix of 8·k bytes is a valid payload. Reference: `orbitql_format.ProgressiveCodebook`.

```
z  = W · (x − mu)                         # 64 floats (same projection as section 1)
q  = clip(floor(z / s) + 128, 0, 255)     # 64 × 8 bits, symmetric step s per dimension
bytes 8p .. 8p+7  = bit (7 − p) of q[0..63], packed (dimension i -> byte i div 8, bit 7 − i mod 8)
```

Bytes 0–7 carry the most significant bit of all 64 dimensions, bytes 8–15 the next bit, and so on.
A receiver holding the first 8·k bytes rebuilds each dimension at k bits (centre of the remaining range).

| Prefix sent | × less than raw tile | Accuracy on unseen questions (K = 20) | Gap to full data |
|---:|---:|---:|---:|
| 8 B | 13,312 | 95.8% | −2.2 pt |
| 16 B | 6,656 | 97.2% | −0.9 pt |
| 32 B | 3,328 | 98.1% | +0.1 pt |
| 64 B | 1,664 | 98.0% | 0.0 pt |

Rule written before the test: 16-byte prefix within 1 point and 64 bytes within 0.5 point. It passes.
Example: 16 bytes for every tile and the full 64 bytes for 10% of tiles average about 21 bytes per tile,
roughly 5,000× less than the resampled 13-band tiles, or about 1,600× less than the raw sensor data.

Open for v0.2: a scene-batch field for the prefix length, refinement batches that carry bytes 16–63 for
selected tile indices, and flag bit 1 in `flags` to mark the progressive layout.

## 6. Other open points for v0.2

- Projected-coordinate grids (UTM) as an alternative to the lat/lon step model.
- Optional per-tile quality byte.
- Compression of the scene batch (payloads are near-uniform bytes; little to gain).
- Registry of `codebook_id` values across operators.
