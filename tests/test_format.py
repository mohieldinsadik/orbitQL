"""Run: python -m pytest tests  (or: python tests/test_format.py)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import orbitql_format as F


def _cb(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(2000, 512)) @ rng.normal(size=(512, 512)) * 0.05
    return F.Codebook.fit(X, codebook_id=7), X


def test_roundtrip_error_small():
    cb, X = _cb()
    Z = (X - cb.mu) @ cb.W.T
    err = np.abs(cb.decode(cb.encode(X)) - Z)
    assert err.max() <= cb.s.max() / 2 + 1e-4


def test_record():
    cb, X = _cb()
    p = cb.encode(X[:1])[0]
    buf = F.pack_record(p, cb.codebook_id, 1797000000, 30.0444, 31.2357)
    assert len(buf) == F.RECORD_BYTES == 80
    r = F.unpack_record(buf)
    assert r["codebook_id"] == 7 and abs(r["lat"] - 30.0444) < 1e-6 and (r["payload"] == p).all()


def test_scene():
    cb, X = _cb()
    P = cb.encode(X[:100]); idx = np.arange(100)
    buf = F.pack_scene(P, idx, 7, 1797000000, 30.0, 31.0, -0.00576, 0.00665, cols=171)
    assert len(buf) == F.SCENE_BYTES + 100 * 66
    s = F.unpack_scene(buf)
    assert (s["payload"] == P).all() and s["lat"].shape == (100,)


def test_search_finds_itself():
    cb, X = _cb()
    P = cb.encode(X)
    assert F.search(cb, P[42], P, k=1)[0] == 42


def test_save_load(tmp_path=None):
    import tempfile
    cb, _ = _cb()
    d = tmp_path or tempfile.mkdtemp()
    path = os.path.join(str(d), "cb.npz"); cb.save(path)
    cb2 = F.Codebook.load(path)
    assert cb2.codebook_id == cb.codebook_id and np.allclose(cb2.W, cb.W)


def test_progressive_prefixes():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3000, 512)) * np.linspace(2, 0.1, 512)
    cb = F.ProgressiveCodebook.fit(X)
    P = cb.encode(X)
    assert P.shape == (3000, 64) and P.dtype == np.uint8
    Z = (X - cb.mu) @ cb.W.T
    errs = [np.abs(cb.decode(P[:, :k]) - Z).mean() for k in (8, 16, 32, 64)]
    assert all(a > b for a, b in zip(errs, errs[1:]))          # longer prefix -> smaller error
    assert np.abs(cb.decode(P) - np.clip(Z, -127.5 * cb.s, 127.5 * cb.s)).max() <= cb.s.max() / 2 + 1e-4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
