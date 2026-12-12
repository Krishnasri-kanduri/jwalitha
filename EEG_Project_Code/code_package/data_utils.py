import glob
import json
import numpy as np

PROC_DIR = 'processed'


def load_all():
    files = sorted(glob.glob(f'{PROC_DIR}/sub-*.npz'))
    Xs, ys, subj = [], [], []
    for i, f in enumerate(files):
        print(f"Loading {f}")
        d = np.load(f)
        Xs.append(d['X'])
        ys.append(d['y'])
        subj.append(np.full(d['y'].shape[0], i))
    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    subject_id = np.concatenate(subj, axis=0)
    with open(f'{PROC_DIR}/class_names.json') as fh:
        class_names = json.load(fh)
    print(f"Loaded {len(files)} subjects")
    print(f"Dataset shape: {X.shape}")
    return X, y, subject_id, class_names


def std_features(X):
    """Per-channel standard deviation across the epoch (the feature the base
    paper found most effective for the classical ML models)."""
    return X.std(axis=2)