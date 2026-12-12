import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('/home/claude/results.json') as f:
    R = json.load(f)

plt.rcParams.update({'font.size': 11, 'figure.dpi': 150})

# ---------- 1. Model comparison bar chart (this run) ----------
models = ['KNN', 'SVM', 'MLP', 'CNN-Transformer']
means = [R['summary'][m]['mean_accuracy'] * 100 for m in models]
stds = [R['summary'][m]['std_accuracy'] * 100 for m in models]
colors = ['#9aa5b1', '#9aa5b1', '#9aa5b1', '#2f6feb']

fig, ax = plt.subplots(figsize=(6.5, 4.5))
bars = ax.bar(models, means, yerr=stds, capsize=5, color=colors, edgecolor='white')
ax.axhline(100 / 6, color='#c0392b', linestyle='--', linewidth=1, label='Chance level (16.7%)')
for b, m in zip(bars, means):
    ax.text(b.get_x() + b.get_width() / 2, m + 1, f'{m:.1f}%', ha='center', fontweight='bold')
ax.set_ylabel('Accuracy (%)')
ax.set_title('Classifier comparison on rapid-event visual EEG\n(6-class, Kaneshiro2015 dataset, 3-fold CV)')
ax.set_ylim(0, 35)
ax.legend(loc='upper left')
plt.tight_layout()
plt.savefig('/home/claude/figs/model_comparison.png')
plt.close()

# ---------- 2. Training curve ----------
curve = R['training_curve']
epochs = [c['epoch'] for c in curve]
loss = [c['train_loss'] for c in curve]
vacc = [c['val_acc'] * 100 for c in curve]

fig, ax1 = plt.subplots(figsize=(6.5, 4.5))
ax2 = ax1.twinx()
l1, = ax1.plot(epochs, loss, color='#c0392b', marker='o', label='Train loss')
l2, = ax2.plot(epochs, vacc, color='#2f6feb', marker='s', label='Val accuracy (subsample)')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Training loss', color='#c0392b')
ax2.set_ylabel('Validation accuracy (%)', color='#2f6feb')
ax1.set_title('CNN-Transformer training curve (fold 1)')
ax1.legend(handles=[l1, l2], loc='center right')
plt.tight_layout()
plt.savefig('/home/claude/figs/training_curve.png')
plt.close()

# ---------- 3. Confusion matrix ----------
cm = np.array(R['confusion_matrix'])
cm_norm = cm / cm.sum(axis=1, keepdims=True)
names = [n.replace('_', ' ') for n in R['class_names']]

fig, ax = plt.subplots(figsize=(6, 5.5))
im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=cm_norm.max())
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=40, ha='right')
ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
for i in range(len(names)):
    for j in range(len(names)):
        val = cm_norm[i, j]
        ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                color='white' if val > cm_norm.max() / 2 else 'black', fontsize=9)
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
ax.set_title('CNN-Transformer confusion matrix (best fold)')
fig.colorbar(im, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig('/home/claude/figs/confusion_matrix.png')
plt.close()

# ---------- 4. Comparison against base-paper-reported literature on this dataset ----------
lit = [
    ('LSTM\n(Ahmadieh 2023)', 55.55),
    ('SVM\n(Ahmadieh 2023)', 66.67),
    ('LDA\n(Kalafatovich 2023)', 40.52),
    ('EENet\n(Kalafatovich 2023)', 43.83),
    ('LSTM\n(Kalafatovich 2023)', 38.06),
    ('EEG-Conv\nTransformer', 52.33),
    ('TSCNN\n(Kalafatovich 2023)', 54.28),
]
names_lit = [n for n, _ in lit] + ['Ours:\nCNN-Transformer\n(this run, 3-fold)']
vals_lit = [v for _, v in lit] + [R['summary']['CNN-Transformer']['mean_accuracy'] * 100]
colors_lit = ['#9aa5b1'] * len(lit) + ['#2f6feb']

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(names_lit, vals_lit, color=colors_lit, edgecolor='white')
ax.axhline(100 / 6, color='#c0392b', linestyle='--', linewidth=1, label='Chance level (16.7%)')
for b, v in zip(bars, vals_lit):
    ax.text(b.get_x() + b.get_width() / 2, v + 1, f'{v:.1f}%', ha='center', fontsize=9, fontweight='bold')
ax.set_ylabel('Accuracy (%)')
ax.set_title('Literature-reported baselines on this same dataset\n(base paper Table 2, "Stanford Dataset D4") vs. our run')
ax.set_ylim(0, 78)
plt.xticks(rotation=20, ha='right', fontsize=8)
ax.legend()
plt.tight_layout()
plt.savefig('/home/claude/figs/literature_comparison.png')
plt.close()

print('figures saved')
