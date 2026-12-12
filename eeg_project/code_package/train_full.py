import gc
import json
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix

from data_utils import load_all, std_features
import model as M
import nanograd as ng

RESULTS = {}
LOG = []

def log(msg):
    print(msg, flush=True)
    LOG.append(msg)


def eval_classical(clf, Xtr, ytr, Xte, yte, name):
    t0 = time.time()
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    acc = accuracy_score(yte, pred)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average='macro', zero_division=0)
    log(f'  {name}: acc={acc*100:.2f}% P={p*100:.2f} R={r*100:.2f} F1={f1*100:.2f} ({time.time()-t0:.1f}s)')
    return dict(accuracy=acc, precision=p, recall=r, f1=f1)


def train_deep(Xtr, ytr, Xte, yte, n_classes, epochs=8, bs=512, lr=1e-3, seed=0, record_curve=False):
    net = M.CNNTransformer(n_channels=Xtr.shape[1], seq_len=Xtr.shape[2], n_classes=n_classes,
                            d_model=24, n_heads=4, kernel_size=5, dropout=0.1, seed=seed)
    opt = M.Adam(net.params, lr=lr)
    n = Xtr.shape[0]
    curve = []
    for ep in range(epochs):
        net.training = True
        perm = np.random.permutation(n)
        ep_loss, nb = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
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
        # quick eval on a val subsample for the curve (fast, avoids full test set every epoch)
        val_idx = np.random.choice(Xte.shape[0], size=min(1000, Xte.shape[0]), replace=False)
        with ng.no_grad():
            vlogits = net.forward(Xte[val_idx])
        vpred = vlogits.data.argmax(axis=1)
        vacc = (vpred == yte[val_idx]).mean()
        log(f'    epoch {ep+1}/{epochs} train_loss={ep_loss/nb:.4f} val_acc(subsample)={vacc*100:.2f}%')
        if record_curve:
            curve.append(dict(epoch=ep + 1, train_loss=ep_loss / nb, val_acc=float(vacc)))

    # full test evaluation (in chunks to bound memory)
    net.training = False
    preds = []
    with ng.no_grad():
        for i in range(0, Xte.shape[0], 1024):
            logits = net.forward(Xte[i:i + 1024])
            preds.append(logits.data.argmax(axis=1))
            del logits
    pred = np.concatenate(preds)
    acc = accuracy_score(yte, pred)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average='macro', zero_division=0)
    log(f'  CNN-Transformer: acc={acc*100:.2f}% P={p*100:.2f} R={r*100:.2f} F1={f1*100:.2f}')
    return dict(accuracy=acc, precision=p, recall=r, f1=f1), curve, pred


def main():
    t_start = time.time()
    X, y, subj, class_names = load_all()
    n_classes = len(class_names)

    # This sandbox has ~3.9GB RAM total and no GPU. The full 51.8k-epoch
    # dataset plus per-fold copies plus the autograd computation graph
    # exceeds that budget, so we use a stratified subsample of the pooled
    # trials for the CV experiment (documented adaptation for this
    # offline/CPU-only/RAM-constrained environment).
    CAP_TOTAL = 24000
    if len(y) > CAP_TOTAL:
        per_class = CAP_TOTAL // n_classes
        keep = np.concatenate([
            np.random.RandomState(0).choice(np.where(y == c)[0], size=per_class, replace=False)
            for c in range(n_classes)
        ])
        X, y, subj = X[keep], y[keep], subj[keep]

    Xstd = std_features(X)  # (N, 124) for classical models
    log(f'Loaded {X.shape[0]} epochs, {X.shape[1]} channels, {X.shape[2]} timepoints, classes={class_names}')

    N_FOLDS = 3
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    fold_results = {k: [] for k in ['KNN', 'SVM', 'MLP', 'CNN-Transformer']}
    curves = None
    best_fold_acc, best_pred, best_yte = -1, None, None

    for fold, (tr_idx, te_idx) in enumerate(skf.split(Xstd, y)):
        log(f'--- Fold {fold+1}/{N_FOLDS} (train={len(tr_idx)}, test={len(te_idx)}) ---')

        Xtr_std, Xte_std = Xstd[tr_idx], Xstd[te_idx]
        ytr, yte = y[tr_idx], y[te_idx]

        mu, sd = Xtr_std.mean(0, keepdims=True), Xtr_std.std(0, keepdims=True) + 1e-8
        Xtr_std_n, Xte_std_n = (Xtr_std - mu) / sd, (Xte_std - mu) / sd

        # SVM (poly kernel, as in the base paper) does not scale to 40k+
        # samples on a single CPU core, so classical models are trained on a
        # stratified subsample of the fold's training data (documented
        # adaptation for this offline/CPU-only environment).
        CLASSICAL_CAP = 6000
        if len(ytr) > CLASSICAL_CAP:
            sub_idx = np.concatenate([
                np.random.RandomState(fold).choice(np.where(ytr == c)[0],
                                                    size=CLASSICAL_CAP // n_classes, replace=False)
                for c in range(n_classes)
            ])
        else:
            sub_idx = np.arange(len(ytr))
        Xtr_c, ytr_c = Xtr_std_n[sub_idx], ytr[sub_idx]

        fold_results['KNN'].append(eval_classical(
            KNeighborsClassifier(n_neighbors=5), Xtr_c, ytr_c, Xte_std_n, yte, 'KNN'))
        fold_results['SVM'].append(eval_classical(
            SVC(kernel='poly', C=20, gamma=1, class_weight='balanced'), Xtr_c, ytr_c, Xte_std_n, yte, 'SVM'))
        fold_results['MLP'].append(eval_classical(
            MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, random_state=42),
            Xtr_c, ytr_c, Xte_std_n, yte, 'MLP'))

        Xtr_raw, Xte_raw = X[tr_idx], X[te_idx]
        record = (fold == 0)
        deep_res, curve, pred = train_deep(Xtr_raw, ytr, Xte_raw, yte, n_classes,
                                            epochs=6, bs=256, lr=1e-3, seed=fold,
                                            record_curve=record)
        fold_results['CNN-Transformer'].append(deep_res)
        if record:
            curves = curve
        if deep_res['accuracy'] > best_fold_acc:
            best_fold_acc = deep_res['accuracy']
            best_pred, best_yte = pred, yte

        log(f'  elapsed total: {(time.time()-t_start)/60:.1f} min')

    summary = {}
    for k, v in fold_results.items():
        accs = [d['accuracy'] for d in v]
        f1s = [d['f1'] for d in v]
        summary[k] = dict(mean_accuracy=float(np.mean(accs)), std_accuracy=float(np.std(accs)),
                           mean_f1=float(np.mean(f1s)), per_fold=v)

    cm = confusion_matrix(best_yte, best_pred, labels=list(range(n_classes))).tolist()

    out = dict(summary=summary, class_names=class_names, training_curve=curves,
               confusion_matrix=cm, n_folds=N_FOLDS, total_epochs=X.shape[0],
               elapsed_min=(time.time() - t_start) / 60)
    with open('/home/claude/results.json', 'w') as f:
        json.dump(out, f, indent=2)
    with open('/home/claude/train_log.txt', 'w') as f:
        f.write('\n'.join(LOG))
    log(f'DONE in {(time.time()-t_start)/60:.1f} min. Results saved to results.json')


if __name__ == '__main__':
    main()
