"""Extract per-subject EDF + events.tsv from the BIDS zip, epoch trials, save as .npz.

Epoch window: -0.1s to +0.5s around stimulus onset (matches the very short
0.496s trial duration of this rapid-event dataset while still capturing a
short pre-stimulus baseline, mirroring the base paper's use of a pre-onset
baseline window).
"""
import io
import json
import sys
import time
import zipfile

import numpy as np

sys.path.insert(0, '/home/claude')
from edf_reader import read_edf

ZIP_PATH = r'C:\Users\sumas\Downloads\v1.0.1.zip'
OUT_DIR = '/home/claude/processed'
SUBJECTS = [f'sub-{i}' for i in range(1, 11)]

CLASS_MAP = {
    'human_body': 0, 'human_face': 1, 'animal_body': 2,
    'animal_face': 3, 'fruit_vegetable': 4, 'inanimate_object': 5,
}
CLASS_NAMES = list(CLASS_MAP.keys())

PRE_S, POST_S = 0.1, 0.5  # epoch window around onset

import os
os.makedirs(OUT_DIR, exist_ok=True)


def load_events(zf, subj):
    path = f'{subj}/ses-0/eeg/{subj}_ses-0_task-p300_run-0_events.tsv'
    with zf.open(path) as f:
        lines = f.read().decode('utf-8').splitlines()
    header = lines[0].split('\t')
    onset_i = header.index('onset')
    label_i = header.index('trial_type')
    onsets, labels = [], []
    for line in lines[1:]:
        parts = line.split('\t')
        onsets.append(float(parts[onset_i]))
        labels.append(parts[label_i])
    return np.array(onsets), labels


def extract_subject(zf, subj):
    t0 = time.time()
    edf_path = f'{subj}/ses-0/eeg/{subj}_ses-0_task-p300_run-0_eeg.edf'
    with zf.open(edf_path) as f:
        raw_bytes = f.read()
    # write to a temp buffer path since our reader expects a filepath
    tmp = f'/home/claude/_tmp_{subj}.edf'
    with open(tmp, 'wb') as out:
        out.write(raw_bytes)
    signals, info = read_edf(tmp)
    os.remove(tmp)
    sf = info['sfreq']

    onsets, labels = load_events(zf, subj)
    pre_n, post_n = int(round(PRE_S * sf)), int(round(POST_S * sf))
    epoch_len = pre_n + post_n

    X, y = [], []
    n_total = signals.shape[1]
    for onset, lab in zip(onsets, labels):
        if lab not in CLASS_MAP:
            continue
        center = int(round(onset * sf))
        start, end = center - pre_n, center + post_n
        if start < 0 or end > n_total:
            continue
        X.append(signals[:, start:end])
        y.append(CLASS_MAP[lab])
    X = np.stack(X).astype(np.float32)  # (n_epochs, n_channels, epoch_len)
    y = np.array(y, dtype=np.int64)

    # per-channel z-score using this subject's own epoch statistics
    mu = X.mean(axis=(0, 2), keepdims=True)
    sd = X.std(axis=(0, 2), keepdims=True) + 1e-6
    Xz = (X - mu) / sd

    np.savez_compressed(f'{OUT_DIR}/{subj}.npz', X=Xz, y=y, sfreq=sf)
    print(f'{subj}: {X.shape[0]} epochs, shape {X.shape[1:]}, {time.time()-t0:.1f}s')
    return X.shape[0]


def main():
    with zipfile.ZipFile(ZIP_PATH) as zf:
        total = 0
        for subj in SUBJECTS:
            total += extract_subject(zf, subj)
    print('TOTAL epochs:', total)
    with open(f'{OUT_DIR}/class_names.json', 'w') as f:
        json.dump(CLASS_NAMES, f)


if __name__ == '__main__':
    main()
