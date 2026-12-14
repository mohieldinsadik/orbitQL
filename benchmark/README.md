# Onboard benchmark kit

Measures how fast the OrbitQL encoder runs on your hardware. Needs only `numpy` and `onnxruntime`
(any execution provider).

1. Download from the [latest release](../../../releases/latest) into this folder:
   `orbitql_encoder_int8.onnx`, `orbitql_encoder_fp32.onnx`, `sample_tiles.npy`
   (64 real Sentinel-2 tiles, shape 64 × 13 × 64 × 64).
2. Run:
   ```bash
   pip install numpy onnxruntime
   python benchmark_onboard.py
   python benchmark_onboard.py --model orbitql_encoder_fp32.onnx
   ```
3. Send the printed tables, the hardware and runtime, and power draw if available, to
   mohieldin.sadik@gmail.com.

Reference on a desktop CPU: int8 1.85 ms per tile (batch 32), 54 s per Sentinel-2 scene.
