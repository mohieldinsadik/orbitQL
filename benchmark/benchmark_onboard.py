"""
OrbitQL onboard encoder benchmark.

Measures latency, throughput and memory of the OrbitQL encoder on the target hardware.
Needs only numpy and onnxruntime (any execution provider: CPU, CUDA, TensorRT, OpenVINO, ...).

    python benchmark_onboard.py                          # int8 model, default provider
    python benchmark_onboard.py --model orbitql_encoder_fp32.onnx
    python benchmark_onboard.py --providers TensorrtExecutionProvider CUDAExecutionProvider

Input:  float32 tensor (batch, 13, 64, 64) = Sentinel-2 L1C bands
        [B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B10, B11, B12], reflectance x 10000, divided by 10000.
Output: float32 embedding (batch, 512). Onboard, orbitql_format.Codebook.encode() turns it into the
        64-byte payload (about 33,000 extra multiply-adds per tile, negligible next to the encoder).
Models: download orbitql_encoder_int8.onnx (and optionally _fp32) from the GitHub release into this folder.
"""
import argparse, os, platform, time
import numpy as np
import onnxruntime as ort

S2_SCENE_TILES = (10980 // 64) ** 2


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except Exception:  # noqa: BLE001
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="orbitql_encoder_int8.onnx")
    ap.add_argument("--providers", nargs="*", default=None)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0, help="0 = runtime default")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    model = a.model if os.path.isabs(a.model) else os.path.join(here, a.model)
    opts = ort.SessionOptions()
    if a.threads:
        opts.intra_op_num_threads = a.threads
    m0 = rss_mb()
    sess = ort.InferenceSession(model, opts, providers=a.providers or ort.get_available_providers())
    sample = os.path.join(here, "sample_tiles.npy")
    X = np.load(sample) if os.path.exists(sample) else np.random.rand(64, 13, 64, 64).astype(np.float32) * 0.3
    print(f"Model: {os.path.basename(model)} ({os.path.getsize(model)/1e6:.1f} MB)")
    print(f"Providers: {sess.get_providers()}")
    print(f"Machine: {platform.machine()} {platform.processor()} | {os.cpu_count()} logical cores | onnxruntime {ort.__version__}")
    print(f"\n{'batch':>5} {'p50 ms/tile':>12} {'p95 ms/tile':>12} {'tiles/s':>9} {'S2 scene (s)':>13}")
    for bs in a.batches:
        xb = np.concatenate([X] * (bs // len(X) + 1))[:bs]
        for _ in range(5):
            sess.run(None, {"tiles": xb})
        ts = []
        for _ in range(a.reps):
            t0 = time.perf_counter(); sess.run(None, {"tiles": xb}); ts.append(time.perf_counter() - t0)
        ts = np.array(ts) / bs * 1000
        p50, p95 = np.percentile(ts, 50), np.percentile(ts, 95)
        print(f"{bs:5d} {p50:12.2f} {p95:12.2f} {1000/p50:9.0f} {p50*S2_SCENE_TILES/1000:13.0f}")
    print(f"\nProcess memory: {rss_mb():.0f} MB (before loading model: {m0:.0f} MB)")
    print("S2 scene = one 110 x 110 km Sentinel-2 granule cut into 64 x 64 tiles at 10 m.")
    print("Please also note power draw (W) if your platform reports it.")


if __name__ == "__main__":
    main()
