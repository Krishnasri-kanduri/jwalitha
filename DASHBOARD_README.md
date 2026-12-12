# EEG Visual Perception Decoder — Live Dashboard

This adds a working web dashboard on top of the trained model: upload a
preprocessed EEG epoch and see the model's predicted category + confidence.

## New files in this update
- `model.py` — same model as before, **plus** `save_weights()` / `load_weights()`
  so a trained model can be reused without retraining every time.
- `train_final_model.py` — trains one final deployable model (90/10 train/held-out
  split, same architecture as `train_full.py`: d_model=32, 15 epochs, LR decay),
  saves its weights to `model_weights.npz` + metadata to `model_meta.json`, and
  exports a handful of real held-out epochs into `demo_samples/` so you have
  ready-to-upload files for demoing.
- `dashboard.py` — the Streamlit dashboard itself.

## Setup (one-time)

```powershell
pip install streamlit
```

## Steps

**1. Make sure `build_dataset.py`'s `ZIP_PATH` still points at your dataset zip**
(same edit you already made — this file is otherwise unchanged), and that
`processed/*.npz` already exists from before. If not:
```powershell
python build_dataset.py
```

**2. Train and save the deployable model** (this is separate from `train_full.py`
— that one does cross-validation for your report; this one trains a single
final model and saves its weights for the dashboard to use):
```powershell
python train_final_model.py
```
This takes roughly as long as one fold of `train_full.py` (~15-30 min depending
on your machine). When it finishes you'll have:
- `model_weights.npz` — the trained model
- `model_meta.json` — held-out accuracy, F1, confusion matrix
- `demo_samples/` — 3 real held-out EEG epochs per class, ready to upload

**3. Launch the dashboard:**
```powershell
streamlit run dashboard.py
```
This opens a browser tab (usually `http://localhost:8501`). You can either
upload one of the files from `demo_samples/` using the file uploader, or pick
one directly from the dropdown in "Option B" — no need to leave the browser.

## Important: what counts as a valid upload

The model takes **preprocessed EEG epochs**, not raw files or images — a
`.npz` with a key `'X'` shaped `(124, 37)` (optionally `'y'` with the true
label, 0-5, if you want the dashboard to show correct/incorrect). The
`demo_samples/` files are in exactly this format, which is why they're the
easiest way to demo this live — for a real new EEG recording you'd need to
run it through the same epoching + z-scoring steps in `build_dataset.py`
first.
