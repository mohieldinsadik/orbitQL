"""
OrbitQL Embedding Format v0.1 - reference implementation.

One image tile -> 64 bytes. The pipeline has two halves that must share the same *codebook*:

  onboard   x (512 floats from the encoder)  ->  z = W (x - mu)          (64 floats)
                                              ->  q = round((z - lo) / s) (64 uint8)  = the payload
  ground    q  ->  z' = q * s + lo  ->  similarity search / linear probes for new questions

A codebook (mu, W, lo, s) is fitted once on the ground, uploaded with the encoder, and identified by
a 16-bit codebook id carried in every record. See SPEC.md.

Only numpy is required.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

VERSION = 1
PAYLOAD_BYTES = 64
HEADER_FMT = "<BBHIii"            # version, flags, codebook_id, unix time, lat e7, lon e7
HEADER_BYTES = struct.calcsize(HEADER_FMT)   # 16
RECORD_BYTES = HEADER_BYTES + PAYLOAD_BYTES  # 80
SCENE_FMT = "<BBHIiiiiHH"         # version, flags, codebook_id, time, lat0 e7, lon0 e7, dlat e9, dlon e9, cols, n
SCENE_BYTES = struct.calcsize(SCENE_FMT)     # 28


@dataclass
class Codebook:
    """Projection + quantisation shared by the satellite and the ground."""
    codebook_id: int
    mu: np.ndarray      # (D,)      float32, D = encoder width (512 for ResNet-18)
    W: np.ndarray       # (64, D)   float32, rows = principal directions
    lo: np.ndarray      # (64,)     float32
    s: np.ndarray       # (64,)     float32, step per dimension

    @classmethod
    def fit(cls, X: np.ndarray, codebook_id: int = 1, dims: int = PAYLOAD_BYTES) -> "Codebook":
        """Fit on ground features X (N, D): PCA to `dims`, then per-dimension 8-bit range."""
        X = np.asarray(X, np.float64)
        mu = X.mean(0)
        _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
        W = Vt[:dims]
        Z = (X - mu) @ W.T
        lo, hi = Z.min(0), Z.max(0)
        s = np.where(hi > lo, (hi - lo) / 255.0, 1.0)
        f32 = lambda a: np.ascontiguousarray(a, np.float32)
        return cls(codebook_id, f32(mu), f32(W), f32(lo), f32(s))

    # onboard: about 33k multiply-adds per tile on top of the encoder
    def encode(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, np.float32) - self.mu) @ self.W.T
        return np.clip(np.round((Z - self.lo) / self.s), 0, 255).astype(np.uint8)

    # ground
    def decode(self, Q: np.ndarray) -> np.ndarray:
        return np.asarray(Q, np.float32) * self.s + self.lo

    def save(self, path: str) -> None:
        np.savez(path, codebook_id=self.codebook_id, mu=self.mu, W=self.W, lo=self.lo, s=self.s)

    @classmethod
    def load(cls, path: str) -> "Codebook":
        d = np.load(path)
        return cls(int(d["codebook_id"]), d["mu"], d["W"], d["lo"], d["s"])


# ---------------------------------------------------------------- records
def pack_record(payload: np.ndarray, codebook_id: int, unix_time: int, lat: float, lon: float, flags: int = 0) -> bytes:
    """Standalone record: 16-byte header + 64-byte payload = 80 bytes."""
    p = np.asarray(payload, np.uint8)
    assert p.shape == (PAYLOAD_BYTES,)
    hdr = struct.pack(HEADER_FMT, VERSION, flags, codebook_id, unix_time, round(lat * 1e7), round(lon * 1e7))
    return hdr + p.tobytes()


def unpack_record(buf: bytes) -> dict:
    v, flags, cb, t, lat, lon = struct.unpack_from(HEADER_FMT, buf)
    if v != VERSION:
        raise ValueError(f"unsupported version {v}")
    payload = np.frombuffer(buf, np.uint8, PAYLOAD_BYTES, HEADER_BYTES)
    return dict(version=v, flags=flags, codebook_id=cb, unix_time=t, lat=lat / 1e7, lon=lon / 1e7, payload=payload)


def pack_scene(payloads: np.ndarray, tile_index: np.ndarray, codebook_id: int, unix_time: int,
               lat0: float, lon0: float, dlat: float, dlon: float, cols: int, flags: int = 0) -> bytes:
    """Scene batch: one 28-byte header, then per tile a 2-byte index + 64-byte payload (66 bytes/tile).
    Tile k sits at row k // cols, col k % cols; its centre is (lat0 + row*dlat, lon0 + col*dlon)."""
    P = np.asarray(payloads, np.uint8); idx = np.asarray(tile_index, np.uint16)
    assert P.ndim == 2 and P.shape[1] == PAYLOAD_BYTES and len(idx) == len(P)
    hdr = struct.pack(SCENE_FMT, VERSION, flags, codebook_id, unix_time, round(lat0 * 1e7), round(lon0 * 1e7),
                      round(dlat * 1e9), round(dlon * 1e9), cols, len(P))
    body = np.empty(len(P), dtype=[("i", "<u2"), ("p", "u1", PAYLOAD_BYTES)])
    body["i"], body["p"] = idx, P
    return hdr + body.tobytes()


def unpack_scene(buf: bytes) -> dict:
    v, flags, cb, t, lat0, lon0, dlat, dlon, cols, n = struct.unpack_from(SCENE_FMT, buf)
    if v != VERSION:
        raise ValueError(f"unsupported version {v}")
    body = np.frombuffer(buf, dtype=[("i", "<u2"), ("p", "u1", PAYLOAD_BYTES)], count=n, offset=SCENE_BYTES)
    ii = body["i"].astype(np.int64)
    rows, cs = ii // cols, ii % cols
    return dict(version=v, flags=flags, codebook_id=cb, unix_time=t, tile_index=body["i"].copy(),
                lat=lat0 / 1e7 + rows * dlat / 1e9, lon=lon0 / 1e7 + cs * dlon / 1e9, payload=body["p"].copy())


# ---------------------------------------------------------------- search
def search(codebook: Codebook, query: np.ndarray, payloads: np.ndarray, k: int = 10) -> np.ndarray:
    """Indices of the k tiles most similar (cosine) to `query` (a payload or a decoded vector)."""
    q = codebook.decode(query) if np.asarray(query).dtype == np.uint8 else np.asarray(query, np.float32)
    Z = codebook.decode(payloads)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    q = q / (np.linalg.norm(q) + 1e-9)
    return np.argsort(-(Z @ q))[:k]
