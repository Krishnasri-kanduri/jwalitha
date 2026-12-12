import json as _json
import numpy as np
import nanograd as ng
from nanograd import Tensor


def json_dumps(d):
    return _json.dumps(d)


def json_loads(s):
    return _json.loads(s)


class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            g = p.grad + self.wd * p.data
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            mhat = self.m[i] / (1 - self.b1 ** self.t)
            vhat = self.v[i] / (1 - self.b2 ** self.t)
            p.data -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


class CNNTransformer:
    """1D-CNN front end (local temporal + channel-mixing feature extraction)
    followed by a Transformer encoder block (self-attention over the time
    axis) and a classification head. Built from scratch on nanograd since
    TensorFlow/PyTorch are not available in this offline environment.
    """

    def __init__(self, n_channels=124, seq_len=37, n_classes=6,
                 d_model=32, n_heads=4, ff_mult=4, kernel_size=5, dropout=0.1, seed=0):
        rng = np.random.RandomState(seed)
        self.n_channels, self.seq_len, self.n_classes = n_channels, seq_len, n_classes
        self.d_model, self.n_heads = d_model, n_heads
        self.dh = d_model // n_heads
        self.dropout_p = dropout
        self.training = True

        def U(shape, fan_in):
            s = 1.0 / np.sqrt(fan_in)
            return Tensor(rng.uniform(-s, s, size=shape))

        # --- 1D-CNN block: pointwise channel-mix conv, then temporal conv ---
        self.conv1_w = U((d_model, n_channels, 1), n_channels)      # 1x1 conv: channel mixing 124->d_model
        self.conv1_b = Tensor(np.zeros(d_model))
        self.conv2_w = U((d_model, d_model, kernel_size), d_model * kernel_size)  # temporal conv
        self.conv2_b = Tensor(np.zeros(d_model))
        self.k2 = kernel_size

        # --- positional embedding ---
        self.pos_emb = Tensor(rng.uniform(-0.02, 0.02, size=(seq_len, d_model)))

        # --- transformer encoder (1 block) ---
        self.Wq = U((d_model, d_model), d_model)
        self.Wk = U((d_model, d_model), d_model)
        self.Wv = U((d_model, d_model), d_model)
        self.Wo = U((d_model, d_model), d_model)
        self.bo = Tensor(np.zeros(d_model))
        self.ln1_g = Tensor(np.ones(d_model))
        self.ln1_b = Tensor(np.zeros(d_model))
        self.ff1_w = U((d_model, d_model * ff_mult), d_model)
        self.ff1_b = Tensor(np.zeros(d_model * ff_mult))
        self.ff2_w = U((d_model * ff_mult, d_model), d_model * ff_mult)
        self.ff2_b = Tensor(np.zeros(d_model))
        self.ln2_g = Tensor(np.ones(d_model))
        self.ln2_b = Tensor(np.zeros(d_model))

        # --- classification head ---
        self.head_w = U((d_model, n_classes), d_model)
        self.head_b = Tensor(np.zeros(n_classes))

        self.params = [
            self.conv1_w, self.conv1_b, self.conv2_w, self.conv2_b, self.pos_emb,
            self.Wq, self.Wk, self.Wv, self.Wo, self.bo,
            self.ln1_g, self.ln1_b, self.ff1_w, self.ff1_b, self.ff2_w, self.ff2_b,
            self.ln2_g, self.ln2_b, self.head_w, self.head_b,
        ]
        self.param_names = [
            'conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'pos_emb',
            'Wq', 'Wk', 'Wv', 'Wo', 'bo',
            'ln1_g', 'ln1_b', 'ff1_w', 'ff1_b', 'ff2_w', 'ff2_b',
            'ln2_g', 'ln2_b', 'head_w', 'head_b',
        ]

    def config(self):
        """Architecture hyperparams needed to reconstruct this model before
        loading weights (kernel_size/ff_mult are inferred from shapes)."""
        return dict(n_channels=self.n_channels, seq_len=self.seq_len, n_classes=self.n_classes,
                    d_model=self.d_model, n_heads=self.n_heads, kernel_size=self.k2,
                    dropout=self.dropout_p)

    def save_weights(self, path):
        """Save all trained parameters (+ architecture config) to a single .npz."""
        arrays = {name: p.data for name, p in zip(self.param_names, self.params)}
        arrays['__config__'] = np.array(json_dumps(self.config()))
        np.savez(path, **arrays)

    @classmethod
    def load_weights(cls, path):
        """Reconstruct a CNNTransformer from a .npz saved by save_weights()."""
        data = np.load(path, allow_pickle=False)
        cfg = json_loads(str(data['__config__']))
        net = cls(**cfg)
        for name, p in zip(net.param_names, net.params):
            p.data = data[name].astype(np.float32)
        net.training = False
        return net

    def _dropout(self, x):
        if not self.training or self.dropout_p <= 0:
            return x
        mask = (np.random.rand(*x.data.shape) > self.dropout_p) / (1 - self.dropout_p)
        out = Tensor(x.data * mask, (x,))

        def _backward():
            x.grad += out.grad * mask
        if not ng.NO_GRAD:
            out._backward = _backward
        return out

    def forward(self, x_np):
        """x_np: (B, n_channels, seq_len) numpy array -> logits Tensor (B, n_classes)."""
        x = Tensor(x_np, requires_grad=False)

        # 1D-CNN feature extraction
        h = ng.conv1d_im2col(x, self.conv1_w, self.conv1_b, kernel_size=1)          # (B,D,T)
        h = ng.relu(h)
        h = ng.conv1d_im2col(h, self.conv2_w, self.conv2_b, kernel_size=self.k2,
                              padding=self.k2 // 2)                                  # (B,D,T)
        h = ng.relu(h)
        h = ng.transpose(h, (0, 2, 1))                                              # (B,T,D)

        B, T, D = h.data.shape
        h = ng.add(h, ng.reshape(self.pos_emb, (1, T, D)))
        h = self._dropout(h)

        # --- self attention block ---
        q = ng.linear(h, self.Wq)
        k = ng.linear(h, self.Wk)
        v = ng.linear(h, self.Wv)
        H, dh = self.n_heads, self.dh
        q = ng.transpose(ng.reshape(q, (B, T, H, dh)), (0, 2, 1, 3))  # (B,H,T,dh)
        k = ng.transpose(ng.reshape(k, (B, T, H, dh)), (0, 2, 1, 3))
        v = ng.transpose(ng.reshape(v, (B, T, H, dh)), (0, 2, 1, 3))

        scores = ng.matmul(q, ng.transpose(k, (0, 1, 3, 2)))          # (B,H,T,T)
        scores = ng.scale(scores, 1.0 / np.sqrt(dh))
        attn = ng.softmax_lastdim(scores)
        attn = self._dropout(attn)
        ctx = ng.matmul(attn, v)                                       # (B,H,T,dh)
        ctx = ng.reshape(ng.transpose(ctx, (0, 2, 1, 3)), (B, T, D))
        ctx = ng.linear(ctx, self.Wo, self.bo)
        ctx = self._dropout(ctx)

        h = ng.add(h, ctx)
        h = ng.layernorm(h, self.ln1_g, self.ln1_b)

        ff = ng.linear(h, self.ff1_w, self.ff1_b)
        ff = ng.gelu(ff)
        ff = ng.linear(ff, self.ff2_w, self.ff2_b)
        ff = self._dropout(ff)

        h = ng.add(h, ff)
        h = ng.layernorm(h, self.ln2_g, self.ln2_b)

        pooled = ng.mean_axis(h, axis=1)  # (B,D) global average pool over time
        logits = ng.linear(pooled, self.head_w, self.head_b)
        return logits
