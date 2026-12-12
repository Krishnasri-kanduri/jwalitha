"""Train a single final model (not cross-validation) on a train/held-out
split of the full dataset, save its weights for the dashboard to load, and
export a handful of real held-out epochs as ready-to-upload demo files.
"""
import gc
import json
import os
import time

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from data_utils import load_all
import model as M
import nanograd as ng

OUT_WEIGHTS = 'model_weights.npz'
DEMO_DIR = 'demo_samples'
N_DEMO_PER_CLASS = 3


def main():
    t0 = time.time()
    X, y, subj, class_names = load_all()
    n_classes = len(class_names)
    print(f'Loaded {X.shape[0]} epochs, classes={class_names}')

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.1, stratify=y, random_state=42)
    print(f'train={len(ytr)} held-out={len(yte)}')

    net = M.CNNTransformer(n_channels=X.shape[1], seq_len=X.shape[2], n_classes=n_classes,
                            d_model=32, n_heads=4, kernel_size=5, dropout=0.1, seed=0)
    opt = M.Adam(net.params, lr=1.5e-3)

    EPOCHS, BS = 15, 256
    n = Xtr.shape[0]
    for ep in range(EPOCHS):
        if ep == int(EPOCHS * 0.5) or ep == int(EPOCHS * 0.8):
            opt.lr *= 0.5
            print(f'  lr decayed to {opt.lr:.6f}')
        net.training = True
        perm = np.random.permutation(n)
        ep_loss, nb = 0.0, 0
        for i in range(0, n, BS):
            idx = perm[i:i + BS]
            logits = net.forward(Xtr[idx])
            loss, probs = ng.softmax_cross_entropy(logits, ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.data)
            nb += 1
            del logits, loss, probs
            if nb % 8 == 0:
                gc.collect()
        net.training = False
        val_idx = np.random.choice(len(yte), size=min(1000, len(yte)), replace=False)
        with ng.no_grad():
            vlogits = net.forward(Xte[val_idx])
        vacc = (vlogits.data.argmax(1) == yte[val_idx]).mean()
        print(f'  epoch {ep+1}/{EPOCHS} loss={ep_loss/nb:.4f} val_acc(subsample)={vacc*100:.2f}%  '
              f'({(time.time()-t0)/60:.1f} min elapsed)')

    # final full held-out evaluation
    net.training = False
    preds = []
    with ng.no_grad():
        for i in range(0, len(yte), 1024):
            logits = net.forward(Xte[i:i + 1024])
            preds.append(logits.data.argmax(1))
            del logits
    pred = np.concatenate(preds)
    acc = accuracy_score(yte, pred)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average='macro', zero_division=0)
    print(f'FINAL held-out accuracy={acc*100:.2f}% precision={p*100:.2f}% recall={r*100:.2f}% f1={f1*100:.2f}%')
    cm = confusion_matrix(yte, pred, labels=list(range(n_classes))).tolist()

    net.save_weights(OUT_WEIGHTS)
    with open('model_meta.json', 'w') as f:
        json.dump(dict(class_names=class_names, held_out_accuracy=acc, held_out_f1=f1,
                        confusion_matrix=cm, n_train=len(ytr), n_heldout=len(yte)), f, indent=2)
    print(f'Saved weights to {OUT_WEIGHTS} and metadata to model_meta.json')

    # export demo sample epochs (already preprocessed, ready to upload) from the held-out set
    os.makedirs(DEMO_DIR, exist_ok=True)
    for c in range(n_classes):
        idx_c = np.where(yte == c)[0]
        chosen = np.random.RandomState(1).choice(idx_c, size=min(N_DEMO_PER_CLASS, len(idx_c)), replace=False)
        for j, i in enumerate(chosen):
            fname = f'{DEMO_DIR}/{class_names[c]}_{j+1}.npz'
            np.savez(fname, X=Xte[i].astype(np.float32), y=int(c))
    print(f'Exported demo samples to {DEMO_DIR}/')
    print(f'Total time: {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
"""Train a single final model (not cross-validation) on a train/held-out
split of the full dataset, save its weights for the dashboard to load, and
export a handful of real held-out epochs as ready-to-upload demo files.
"""
import gc
import json
import os
import time

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from data_utils import load_all
import model as M
import nanograd as ng

OUT_WEIGHTS = 'model_weights.npz'
DEMO_DIR = 'demo_samples'
N_DEMO_PER_CLASS = 3


def main():
    t0 = time.time()
    X, y, subj, class_names = load_all()
    n_classes = len(class_names)
    print(f'Loaded {X.shape[0]} epochs, classes={class_names}')

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.1, stratify=y, random_state=42)
    print(f'train={len(ytr)} held-out={len(yte)}')

    net = M.CNNTransformer(n_channels=X.shape[1], seq_len=X.shape[2], n_classes=n_classes,
                            d_model=32, n_heads=4, kernel_size=5, dropout=0.1, seed=0)
    opt = M.Adam(net.params, lr=1.5e-3)

    EPOCHS, BS = 15, 256
    n = Xtr.shape[0]
    for ep in range(EPOCHS):
        if ep == int(EPOCHS * 0.5) or ep == int(EPOCHS * 0.8):
            opt.lr *= 0.5
            print(f'  lr decayed to {opt.lr:.6f}')
        net.training = True
        perm = np.random.permutation(n)
        ep_loss, nb = 0.0, 0
        for i in range(0, n, BS):
            idx = perm[i:i + BS]
            logits = net.forward(Xtr[idx])
            loss, probs = ng.softmax_cross_entropy(logits, ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.data)
            nb += 1
            del logits, loss, probs
            if nb % 8 == 0:
                gc.collect()
        net.training = False
        val_idx = np.random.choice(len(yte), size=min(1000, len(yte)), replace=False)
        with ng.no_grad():
            vlogits = net.forward(Xte[val_idx])
        vacc = (vlogits.data.argmax(1) == yte[val_idx]).mean()
        print(f'  epoch {ep+1}/{EPOCHS} loss={ep_loss/nb:.4f} val_acc(subsample)={vacc*100:.2f}%  '
              f'({(time.time()-t0)/60:.1f} min elapsed)')

    # final full held-out evaluation
    net.training = False
    preds = []
    with ng.no_grad():
        for i in range(0, len(yte), 1024):
            logits = net.forward(Xte[i:i + 1024])
            preds.append(logits.data.argmax(1))
            del logits
    pred = np.concatenate(preds)
    acc = accuracy_score(yte, pred)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average='macro', zero_division=0)
    print(f'FINAL held-out accuracy={acc*100:.2f}% precision={p*100:.2f}% recall={r*100:.2f}% f1={f1*100:.2f}%')
    cm = confusion_matrix(yte, pred, labels=list(range(n_classes))).tolist()

    net.save_weights(OUT_WEIGHTS)
    with open('model_meta.json', 'w') as f:
        json.dump(dict(class_names=class_names, held_out_accuracy=acc, held_out_f1=f1,
                        confusion_matrix=cm, n_train=len(ytr), n_heldout=len(yte)), f, indent=2)
    print(f'Saved weights to {OUT_WEIGHTS} and metadata to model_meta.json')

    # export demo sample epochs (already preprocessed, ready to upload) from the held-out set
    os.makedirs(DEMO_DIR, exist_ok=True)
    for c in range(n_classes):
        idx_c = np.where(yte == c)[0]
        chosen = np.random.RandomState(1).choice(idx_c, size=min(N_DEMO_PER_CLASS, len(idx_c)), replace=False)
        for j, i in enumerate(chosen):
            fname = f'{DEMO_DIR}/{class_names[c]}_{j+1}.npz'
            np.savez(fname, X=Xte[i].astype(np.float32), y=int(c))
    print(f'Exported demo samples to {DEMO_DIR}/')
    print(f'Total time: {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
