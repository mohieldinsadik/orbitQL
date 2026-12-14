"""
Reproduce the main OrbitQL result: 64 bytes per tile answer questions nobody planned at launch.

Protocol (EuroSAT multispectral, real Sentinel-2 L1C tiles, 13 bands, 64 x 64 px = 640 x 640 m):
  1. Encode each tile with a ResNet-18 pretrained on Sentinel-2 (SSL4EO-S12 MoCo, public weights).
  2. Fit the OrbitQL codebook (PCA + 8-bit quantisation) on 7 land-cover classes only, then freeze it.
     This plays the role of what is uploaded to the satellite before launch.
  3. On the ground, ask about the 3 *hidden* classes with only K labelled examples each, using
     a) the full raw 13-band data, b) per-band JPEG, c) the frozen OrbitQL payload (16, 32, 64, 128 bytes).
  4. Average over 3 different choices of hidden classes. Also report retrieval precision P@10.

Install once:   pip install numpy scikit-learn pillow torch timm tifffile
Run:            python reproduce/unseen_questions.py
First run downloads EuroSAT multispectral (~2 GB) and the encoder weights, then encodes 6,000 tiles
(about 20 min on a laptop CPU). Features are cached; later runs take seconds.
Smoke test without data:   python reproduce/unseen_questions.py --mock
"""
import argparse, io, os, sys, time, zipfile, zlib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from orbitql_format import Codebook  # noqa: E402

DATA = os.path.join(HERE, "data")
ZIP_URL = ("https://hf.co/datasets/torchgeo/eurosat/resolve/"
           "1ce6f1bfb56db63fd91b6ecc466ea67f2509774c/EuroSATallBands.zip")
W_URL = ("https://hf.co/torchgeo/resnet18_sentinel2_all_moco/resolve/"
         "5b8cddc9a14f3844350b7f40b85bcd32aed75918/resnet18_sentinel2_all_moco-59bfdff9.pth")
CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
# EuroSAT files store B8A last; the encoder expects B1..B8, B8A, B9, B10, B11, B12.
BAND_ORDER = [0, 1, 2, 3, 4, 5, 6, 7, 12, 8, 9, 10, 11]
RAW_BYTES = 64 * 64 * 13 * 2
DIMS = [16, 32, 64, 128]
KS = [5, 20, 100]
SPLITS = [(0, 5, 9), (1, 4, 7), (2, 3, 8)]


def list_tifs(zf):
    out = []
    for n in zf.namelist():
        if n.lower().endswith(".tif"):
            cls = n.replace("\\", "/").split("/")[-2]
            if cls in CLASSES:
                out.append((n, CLASSES.index(cls)))
    return sorted(out)


def jpeg_per_band(ms, q):
    out = np.empty_like(ms, dtype=np.float32); nbytes = 0
    for b in range(ms.shape[0]):
        u8 = (np.clip(ms[b].astype(np.float32) / 10000.0, 0, 1) * 255).astype(np.uint8)
        buf = io.BytesIO(); Image.fromarray(u8, "L").save(buf, format="JPEG", quality=q)
        nbytes += buf.tell()
        out[b] = np.asarray(Image.open(io.BytesIO(buf.getvalue())), dtype=np.float32) * 10000.0 / 255
    return out, nbytes


def encode(n, seed, jpeg_q):
    cache = os.path.join(HERE, f"features_{n}_{seed}_q{jpeg_q}.npz")
    if os.path.exists(cache):
        print(f"Loaded cached features {os.path.basename(cache)}")
        d = np.load(cache); return {k: d[k] for k in d.files}
    import torch, torch.nn.functional as Fn, timm, tifffile
    os.makedirs(DATA, exist_ok=True)
    zpath = os.path.join(DATA, "EuroSATallBands.zip")
    if not os.path.exists(zpath):
        print("Downloading EuroSAT multispectral (~2 GB, once)...")
        torch.hub.download_url_to_file(ZIP_URL, zpath + ".part", progress=True); os.replace(zpath + ".part", zpath)
    zf = zipfile.ZipFile(zpath); items = list_tifs(zf)
    labels = np.array([c for _, c in items]); idx = np.arange(len(items))
    if n < len(idx):
        idx, _ = train_test_split(idx, train_size=n, stratify=labels, random_state=seed)
    enc = timm.create_model("resnet18", in_chans=13, num_classes=0)
    sd = torch.hub.load_state_dict_from_url(W_URL, progress=True, map_location="cpu", weights_only=True)
    missing, _ = enc.load_state_dict(sd, strict=False)
    assert not [k for k in missing if not k.startswith("fc.")], "encoder weights did not load"
    enc.eval(); torch.set_num_threads(max(1, os.cpu_count() or 1))

    def prep(x):  # official SSL4EO transform: resize 256, centre-crop 224, divide by 10,000
        x = Fn.interpolate(x[:, BAND_ORDER], size=(256, 256), mode="bilinear", align_corners=False)
        return x[:, :, 16:240, 16:240] / 10000.0

    F, Fj, ys, zs, js, bm, bj = [], [], [], [], [], [], []

    def flush():
        with torch.no_grad():
            F.append(enc(prep(torch.from_numpy(np.stack(bm)))).numpy())
            Fj.append(enc(prep(torch.from_numpy(np.stack(bj)))).numpy())
        bm.clear(); bj.clear()

    t0 = time.time()
    for k, i in enumerate(idx):
        name, c = items[i]
        a = tifffile.imread(io.BytesIO(zf.read(name)))
        if a.shape[-1] == 13: a = a.transpose(2, 0, 1)
        a = a.astype(np.uint16)
        zs.append(len(zlib.compress(a.tobytes(), 6)))
        aj, nb = jpeg_per_band(a, jpeg_q); js.append(nb)
        bm.append(a.astype(np.float32)); bj.append(aj); ys.append(c)
        if len(bm) == 64: flush()
        if (k + 1) % 500 == 0:
            el = time.time() - t0
            print(f"  {k+1}/{len(idx)} tiles encoded ({el:.0f} s, ~{el/(k+1)*(len(idx)-k-1)/60:.0f} min left)")
    if bm: flush()
    out = dict(F=np.concatenate(F), Fj=np.concatenate(Fj), y=np.array(ys), zlib=np.array(np.mean(zs)), jpg=np.array(np.mean(js)))
    np.savez(cache, **out); return out


def mock(n, seed):
    rng = np.random.default_rng(seed); y = rng.integers(0, 10, n); base = rng.normal(0, 1, (10, 512))
    f = lambda s: (base[y] * s + rng.normal(0, 1, (n, 512))).astype(np.float32)
    return dict(F=f(.8), Fj=f(.6), y=y, zlib=np.array(70000.0), jpg=np.array(9000.0))


def acc(Xtr, ytr, Xte, yte):
    s = StandardScaler().fit(Xtr)
    return float((LogisticRegression(max_iter=3000).fit(s.transform(Xtr), ytr).predict(s.transform(Xte)) == yte).mean())


def p10(X, y):
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9); S = X @ X.T; np.fill_diagonal(S, -np.inf)
    return float((y[np.argsort(-S, axis=1)[:, :10]] == y[:, None]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000); ap.add_argument("--jpeg", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    D = mock(a.n, a.seed) if a.mock else encode(a.n, a.seed, a.jpeg)
    y, F, Fj, zl, jp = D["y"], D["F"], D["Fj"], float(D["zlib"]), float(D["jpg"])
    rng = np.random.default_rng(a.seed)
    names = ["Raw 13 bands", f"Per-band JPEG q{a.jpeg}"] + [f"OrbitQL {d} B (frozen)" for d in DIMS]
    nbytes = dict(zip(names, [RAW_BYTES, jp] + DIMS))
    res, ret = {}, {}
    for hidden in SPLITS:
        seen = ~np.isin(y, hidden)
        reps = {names[0]: F, names[1]: Fj}
        for d in DIMS:
            cb = Codebook.fit(F[seen], dims=d)          # fitted before launch, on known classes only
            reps[f"OrbitQL {d} B (frozen)"] = cb.decode(cb.encode(F))
        hid = np.where(~seen)[0]
        pool, te = train_test_split(hid, test_size=0.5, stratify=y[hid], random_state=a.seed)
        for K in KS:
            tr = np.concatenate([rng.choice(pool[y[pool] == c], min(K, int((y[pool] == c).sum())), replace=False) for c in hidden])
            for nme, X in reps.items():
                res.setdefault((nme, K), []).append(acc(X[tr], y[tr], X[te], y[te]))
        for nme, X in reps.items():
            ret.setdefault(nme, []).append(p10(X[hid], y[hid]))
    print(f"\nQUESTIONS UNKNOWN AT LAUNCH (3 hidden classes, mean of {len(SPLITS)} splits, chance = 33%)\n")
    print(f"{'Representation':26s} {'Bytes':>8s} " + " ".join(f"{'K='+str(k):>8s}" for k in KS) + f" {'P@10':>8s}")
    for nme in names:
        print(f"{nme:26s} {nbytes[nme]:8.0f} " + " ".join(f"{np.mean(res[(nme,k)])*100:7.1f}%" for k in KS)
              + f" {np.mean(ret[nme])*100:7.1f}%")
    print(f"{'Onboard frozen classifier':26s} {1:8d} " + " ".join(f"{'n/a':>8s}" for _ in KS) + "      n/a  (cannot answer new classes)")
    full = np.mean(res[(names[0], 20)])
    print()
    for d in DIMS:
        e = np.mean(res[(f"OrbitQL {d} B (frozen)", 20)])
        print(f"K=20: {d:>3d} B = {e*100:.1f}% vs {full*100:.1f}% raw ({100*(e-full):+.1f} pt), "
              f"{RAW_BYTES/d:.0f}x smaller than raw, {zl/d:.0f}x smaller than lossless (zlib {zl:.0f} B)")
    if a.mock: print("\n(--mock: synthetic numbers, meaningless.)")


if __name__ == "__main__":
    main()
