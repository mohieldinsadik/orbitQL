# Reproduce the unseen-questions result

```bash
pip install numpy scikit-learn pillow torch timm tifffile
python reproduce/unseen_questions.py          # ~2 GB download, ~20 min first run, seconds afterwards
python reproduce/unseen_questions.py --mock   # 10-second smoke test, synthetic data
```

Expected (K = 20, mean of 3 splits): OrbitQL 64 B ≈ 97.7% vs raw 13 bands ≈ 97.8%. See ../RESULTS.md.
