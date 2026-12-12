# EEG Rapid-Event Visual Classification — Hybrid 1D-CNN + Transformer

## Files
- `edf_reader.py` — from-scratch EDF file parser (numpy only)
- `build_dataset.py` — extracts & epochs all 10 subjects from the BIDS zip into `processed/*.npz`
- `nanograd.py` — minimal reverse-mode autodiff engine (gradient-checked), used since
  TensorFlow/PyTorch were not installable in the offline sandbox this was built in
- `model.py` — the hybrid 1D-CNN + Transformer model + Adam optimizer, built on nanograd
- `data_utils.py` — pooled data loading + feature extraction helpers
- `train_full.py` — main experiment script: KNN/SVM/MLP baselines + CNN-Transformer, 3-fold CV
- `make_figs.py` — generates all report figures from results.json
- `results.json` — the actual results produced by this run
- `train_log.txt` — full training log

## Reproducing
1. Place the dataset zip (Kaneshiro2015 BIDS EEG dataset) somewhere, update `ZIP_PATH` in
   `build_dataset.py`, and run it to produce `processed/*.npz`.
2. Run `python3 train_full.py` to reproduce the experiment (takes ~10 min on a single CPU core).
3. Run `python3 make_figs.py` to regenerate the charts.

## Scaling up (recommended next steps)
This was built and trained entirely on a single CPU core with ~3.9GB RAM and no internet
access, which is why the experiment uses a 24,000-trial subsample, 3-fold CV, and a small
d_model=24. With a GPU + PyTorch/TensorFlow, straightforward next steps are: use the full
~51,800 trials, 5-fold CV (to match the base paper), more epochs, a larger d_model, and a
second transformer layer.
