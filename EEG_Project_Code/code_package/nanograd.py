"""A tiny reverse-mode autodiff engine over numpy arrays.
Just enough ops (matmul, add, relu, softmax, layernorm, conv1d-via-im2col)
to build and train a small 1D-CNN + Transformer classifier with no
TensorFlow/PyTorch dependency (neither is installed / installable offline
in this environment).
"""
import numpy as np


import contextlib

NO_GRAD = False


@contextlib.contextmanager
def no_grad():
    """Skip building the autograd graph (and skip allocating/retaining big
    intermediate arrays in backward closures) for pure inference passes.
    Crucial for memory: this sandbox has ~3.9GB RAM and no GPU."""
    global NO_GRAD
    prev = NO_GRAD
    NO_GRAD = True
    try:
        yield
    finally:
        NO_GRAD = prev


class Tensor:
    __slots__ = ('data', 'grad', '_backward', '_prev', 'requires_grad')

    def __init__(self, data, _prev=(), requires_grad=True):
        self.data = np.asarray(data, dtype=np.float32)
        if NO_GRAD:
            self.grad = None
            self._prev = ()
        else:
            self.grad = np.zeros_like(self.data)
            self._prev = _prev
        self._backward = lambda: None
        self.requires_grad = requires_grad

    def __repr__(self):
        return f"Tensor(shape={self.data.shape})"

    def zero_grad(self):
        self.grad = np.zeros_like(self.data)

    def backward(self):
        topo, visited = [], set()

        def build(v):
            if id(v) not in visited:
                visited.add(id(v))
                for p in v._prev:
                    build(p)
                topo.append(v)
        build(self)
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()


def _unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


def add(a, b):
    out = Tensor(a.data + b.data, (a, b))

    def _backward():
        a.grad += _unbroadcast(out.grad, a.data.shape)
        b.grad += _unbroadcast(out.grad, b.data.shape)
    if not NO_GRAD:
        out._backward = _backward
    return out


def matmul(a, b):
    out = Tensor(a.data @ b.data, (a, b))

    def _backward():
        a.grad += out.grad @ np.swapaxes(b.data, -1, -2)
        b.grad += np.swapaxes(a.data, -1, -2) @ out.grad
    if not NO_GRAD:
        out._backward = _backward
    return out


def relu(a):
    out = Tensor(np.maximum(0, a.data), (a,))

    def _backward():
        a.grad += (a.data > 0) * out.grad
    if not NO_GRAD:
        out._backward = _backward
    return out


def gelu(a):
    x = a.data
    c = np.sqrt(2 / np.pi)
    tanh_arg = c * (x + 0.044715 * x ** 3)
    t = np.tanh(tanh_arg)
    y = 0.5 * x * (1 + t)
    out = Tensor(y, (a,))

    def _backward():
        sech2 = 1 - t ** 2
        dtanh = c * (1 + 3 * 0.044715 * x ** 2)
        dy = 0.5 * (1 + t) + 0.5 * x * sech2 * dtanh
        a.grad += dy * out.grad
    if not NO_GRAD:
        out._backward = _backward
    return out


def layernorm(a, gamma, beta, eps=1e-5):
    x = a.data
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    xhat = (x - mu) / np.sqrt(var + eps)
    y = xhat * gamma.data + beta.data
    out = Tensor(y, (a, gamma, beta))

    def _backward():
        N = x.shape[-1]
        g = out.grad * gamma.data
        std_inv = 1.0 / np.sqrt(var + eps)
        dxhat = g
        dvar = np.sum(dxhat * (x - mu) * -0.5 * std_inv ** 3, axis=-1, keepdims=True)
        dmu = np.sum(dxhat * -std_inv, axis=-1, keepdims=True) + dvar * np.mean(-2 * (x - mu), axis=-1, keepdims=True)
        dx = dxhat * std_inv + dvar * 2 * (x - mu) / N + dmu / N
        a.grad += dx
        gamma.grad += np.sum(out.grad * xhat, axis=tuple(range(x.ndim - 1)))
        beta.grad += np.sum(out.grad, axis=tuple(range(x.ndim - 1)))
    if not NO_GRAD:
        out._backward = _backward
    return out


def softmax_lastdim(a):
    x = a.data
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    s = e / e.sum(axis=-1, keepdims=True)
    out = Tensor(s, (a,))

    def _backward():
        g = out.grad
        dot = np.sum(g * s, axis=-1, keepdims=True)
        a.grad += s * (g - dot)
    if not NO_GRAD:
        out._backward = _backward
    return out


def softmax_cross_entropy(logits, y_idx):
    """logits: Tensor (B, C). y_idx: int array (B,). Returns scalar Tensor loss, probs array."""
    x = logits.data
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    probs = e / e.sum(axis=-1, keepdims=True)
    B = x.shape[0]
    ll = -np.log(probs[np.arange(B), y_idx] + 1e-12)
    loss_val = ll.mean()
    out = Tensor(loss_val, (logits,))

    def _backward():
        g = probs.copy()
        g[np.arange(B), y_idx] -= 1
        g /= B
        logits.grad += g * out.grad
    if not NO_GRAD:
        out._backward = _backward
    return out, probs


def flatten(a, start=1):
    shp = a.data.shape
    new_shape = shp[:start] + (int(np.prod(shp[start:])),)
    out = Tensor(a.data.reshape(new_shape), (a,))

    def _backward():
        a.grad += out.grad.reshape(shp)
    if not NO_GRAD:
        out._backward = _backward
    return out


def mean_axis(a, axis):
    out = Tensor(a.data.mean(axis=axis), (a,))
    n = a.data.shape[axis]

    def _backward():
        g = np.expand_dims(out.grad, axis) / n
        a.grad += np.broadcast_to(g, a.data.shape)
    if not NO_GRAD:
        out._backward = _backward
    return out


def conv1d_im2col(x_tensor, weight, bias, kernel_size, stride=1, padding=0):
    """x_tensor: (B, Cin, T). weight: Tensor (Cout, Cin, K). bias: Tensor (Cout,).
    Returns Tensor (B, Cout, Tout)."""
    x = x_tensor.data
    B, Cin, T = x.shape
    if padding > 0:
        x_p = np.zeros((B, Cin, T + 2 * padding))
        x_p[:, :, padding:padding + T] = x
    else:
        x_p = x
    Tp = x_p.shape[-1]
    Tout = (Tp - kernel_size) // stride + 1
    # build im2col matrix: (B, Tout, Cin*K)
    idx = np.arange(kernel_size)[None, :] + stride * np.arange(Tout)[:, None]  # (Tout,K)
    cols = x_p[:, :, idx]  # (B, Cin, Tout, K)
    cols = cols.transpose(0, 2, 1, 3).reshape(B, Tout, Cin * kernel_size)  # (B,Tout,Cin*K)

    Wm = weight.data.reshape(weight.data.shape[0], -1)  # (Cout, Cin*K)
    out_val = cols @ Wm.T + bias.data  # (B,Tout,Cout)
    out_val = out_val.transpose(0, 2, 1)  # (B,Cout,Tout)
    out = Tensor(out_val, (x_tensor, weight, bias))

    def _backward():
        g = out.grad.transpose(0, 2, 1)  # (B,Tout,Cout)
        dWm = np.einsum('bto,btc->oc', g, cols)
        weight.grad += dWm.reshape(weight.data.shape)
        bias.grad += g.sum(axis=(0, 1))
        dcols = g @ Wm  # (B,Tout,Cin*K)
        dcols = dcols.reshape(B, Tout, Cin, kernel_size).transpose(0, 2, 1, 3)  # (B,Cin,Tout,K)
        dx_p = np.zeros_like(x_p)
        for k in range(kernel_size):
            np.add.at(dx_p, (slice(None), slice(None), idx[:, k]), dcols[:, :, :, k])
        if padding > 0:
            x_tensor.grad += dx_p[:, :, padding:padding + T]
        else:
            x_tensor.grad += dx_p
    if not NO_GRAD:
        out._backward = _backward
    return out


def maxpool1d(x_tensor, pool=2):
    x = x_tensor.data
    B, C, T = x.shape
    Tout = T // pool
    xr = x[:, :, :Tout * pool].reshape(B, C, Tout, pool)
    out_val = xr.max(axis=-1)
    argmax = xr.argmax(axis=-1)
    out = Tensor(out_val, (x_tensor,))

    def _backward():
        dxr = np.zeros_like(xr)
        gi, ci, ti = np.meshgrid(np.arange(B), np.arange(C), np.arange(Tout), indexing='ij')
        dxr[gi, ci, ti, argmax] = out.grad
        dx = np.zeros_like(x)
        dx[:, :, :Tout * pool] = dxr.reshape(B, C, Tout * pool)
        x_tensor.grad += dx
    if not NO_GRAD:
        out._backward = _backward
    return out


def reshape(a, shape):
    orig_shape = a.data.shape
    out = Tensor(a.data.reshape(shape), (a,))

    def _backward():
        a.grad += out.grad.reshape(orig_shape)
    if not NO_GRAD:
        out._backward = _backward
    return out


def transpose(a, axes):
    out = Tensor(np.transpose(a.data, axes), (a,))
    inv = np.argsort(axes)

    def _backward():
        a.grad += np.transpose(out.grad, inv)
    if not NO_GRAD:
        out._backward = _backward
    return out


def scale(a, k):
    out = Tensor(a.data * k, (a,))

    def _backward():
        a.grad += out.grad * k
    if not NO_GRAD:
        out._backward = _backward
    return out


def add_bias_lastdim(a, b):
    """a: (..., D), b: Tensor (D,) broadcast add."""
    out = Tensor(a.data + b.data, (a, b))

    def _backward():
        a.grad += out.grad
        b.grad += out.grad.reshape(-1, out.grad.shape[-1]).sum(axis=0)
    if not NO_GRAD:
        out._backward = _backward
    return out


def linear(x, W, b=None):
    """x: Tensor (..., Din). W: Tensor (Din, Dout). b: Tensor (Dout,) or None."""
    orig_shape = x.data.shape
    Din = orig_shape[-1]
    x2 = x.data.reshape(-1, Din)
    y2 = x2 @ W.data
    if b is not None:
        y2 = y2 + b.data
    out_shape = orig_shape[:-1] + (W.data.shape[-1],)
    prevs = (x, W) + ((b,) if b is not None else ())
    out = Tensor(y2.reshape(out_shape), prevs)

    def _backward():
        g2 = out.grad.reshape(-1, W.data.shape[-1])
        x.grad += (g2 @ W.data.T).reshape(orig_shape)
        W.grad += x2.T @ g2
        if b is not None:
            b.grad += g2.sum(axis=0)
    if not NO_GRAD:
        out._backward = _backward
    return out


def param(shape, scale=None, name=''):
    if scale is None:
        fan_in = shape[-1] if len(shape) > 1 else shape[0]
        scale = 1.0 / np.sqrt(fan_in)
    data = np.random.uniform(-scale, scale, size=shape)
    return Tensor(data)
