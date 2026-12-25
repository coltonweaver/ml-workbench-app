"""``torch.nn.functional``."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .. import _dtypes as dt
from .. import _kernels
from .._functions import (  # noqa: F401
    clamp, fit, log_softmax, maximum, mean, needs, norm, record, relu, sigmoid, softmax, sum, tanh, where, wrap,
)
from .._tensor import Tensor, array_of, matmul, ndarray, one_dim

# ---- activations ----------------------------------------------------------------------

_SQRT_2_PI = math.sqrt(2 / math.pi)


def gelu(input: Tensor, approximate: str = "none") -> Tensor:  # noqa: A002
    a = input._a
    if approximate == "tanh":
        inner = _SQRT_2_PI * (a + 0.044715 * a * a * a)
        t = np.tanh(inner)
        out = wrap(0.5 * a * (1 + t), input._bf)

        def run(g: ndarray):
            slope = 0.5 * (1 + t) + 0.5 * a * (1 - t * t) * _SQRT_2_PI * (1 + 0.134145 * a * a)
            return (g * slope,)
    else:
        out = wrap(_kernels.gelu(a), input._bf)

        def run(g: ndarray):
            return (g * _kernels.gelu_slope(a),)
    return record(out, (input,), run, "GeluBackward0")


def silu(input: Tensor) -> Tensor:  # noqa: A002
    return input * sigmoid(input)


def leaky_relu(input: Tensor, negative_slope: float = 0.01) -> Tensor:  # noqa: A002
    a = input._a
    slope = np.where(a > 0, 1, negative_slope).astype(a.dtype)
    return record(wrap(a * slope, input._bf), (input,), lambda g: (g * slope,), "LeakyReluBackward0")


def elu(input: Tensor, alpha: float = 1.0) -> Tensor:  # noqa: A002
    a = input._a
    below = alpha * np.expm1(np.minimum(a, 0))
    return record(wrap(np.where(a > 0, a, below), input._bf), (input,), lambda g: (
        g * np.where(a > 0, 1, below + alpha).astype(a.dtype),), "EluBackward0")


def softplus(input: Tensor, beta: float = 1.0) -> Tensor:  # noqa: A002
    a = input._a * beta
    value = np.logaddexp(a, np.zeros((), a.dtype)) / beta
    return record(wrap(value, input._bf), (input,), lambda g: (g / (1 + np.exp(-a)),), "SoftplusBackward0")


def logsigmoid(input: Tensor) -> Tensor:  # noqa: A002
    a = input._a
    value = -np.logaddexp(-a, np.zeros((), a.dtype))
    return record(wrap(value, input._bf), (input,), lambda g: (g / (1 + np.exp(a)),), "LogSigmoidBackward0")


def dropout(input: Tensor, p: float = 0.5, training: bool = True, inplace: bool = False) -> Tensor:  # noqa: A002
    if not 0 <= p <= 1:
        raise ValueError(f"dropout probability has to be between 0 and 1, but got {p}")
    if not training or p == 0:
        return input
    from .._random import default_generator
    keep = default_generator.uniform(input._a.shape, dt.F64) < 1 - p
    scale = (keep / (1 - p) if p < 1 else keep).astype(input._a.dtype)
    return record(wrap(input._a * scale, input._bf), (input,), lambda g: (g * scale,), "DropoutBackward0")


# ---- layers ------------------------------------------------------------------------------

def linear(input: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:  # noqa: A002
    out = matmul(input, weight.t())
    return out if bias is None else out + bias


def embedding(input: Tensor, weight: Tensor) -> Tensor:  # noqa: A002
    idx = input._a
    if idx.dtype.kind not in "iu":
        raise RuntimeError("Expected tensor for argument #1 'indices' to have one of the following scalar types: "
                           f"Long, Int; but got {input.type()} instead (while checking arguments for embedding)")
    if idx.size and (idx.min() < 0 or idx.max() >= weight._a.shape[0]):
        raise IndexError("index out of range in self")
    return weight[input]


def one_hot(tensor: Tensor, num_classes: int = -1) -> Tensor:
    idx = tensor._a
    n = int(idx.max()) + 1 if num_classes == -1 else num_classes
    if idx.size and idx.max() >= n:
        raise RuntimeError("Class values must be smaller than num_classes.")
    return wrap(np.eye(n, dtype=np.int64)[idx])


def layer_norm(input: Tensor, normalized_shape: Any, weight: Tensor | None = None,  # noqa: A002
               bias: Tensor | None = None, eps: float = 1e-5) -> Tensor:
    a = input._a
    shape = tuple(normalized_shape)
    if a.shape[a.ndim - len(shape):] != shape:
        raise RuntimeError(f"Given normalized_shape={list(shape)}, expected input with shape "
                           f"[*, {', '.join(map(str, shape))}], but got input of size{list(a.shape)}")
    axes = tuple(range(a.ndim - len(shape), a.ndim))
    count = math.prod(shape)
    centered = a - a.sum(axis=axes, keepdims=True) / count
    scale = 1 / np.sqrt((centered * centered).sum(axis=axes, keepdims=True) / count + eps)
    unit = centered * scale
    value = unit if weight is None else unit * weight._a
    if bias is not None:
        value = value + bias._a

    def run(g: ndarray):
        gw = fit(g * unit, weight._a) if weight is not None else None
        gb = fit(g, bias._a) if bias is not None else None
        if not needs(input) and input._node is None and not input._req:
            return None, gw, gb
        h = g if weight is None else g * weight._a
        gx = scale * (h - h.sum(axis=axes, keepdims=True) / count
                      - unit * ((h * unit).sum(axis=axes, keepdims=True) / count))
        return gx, gw, gb
    return record(wrap(value, input._bf), (input, weight, bias), run, "NativeLayerNormBackward0")


def rms_norm(input: Tensor, normalized_shape: Any, weight: Tensor | None = None,  # noqa: A002
             eps: float | None = None) -> Tensor:
    dims = tuple(range(-len(tuple(normalized_shape)), 0))
    out = input * (input.pow(2).mean(dims, keepdim=True) + (1e-6 if eps is None else eps)).rsqrt()
    return out if weight is None else out * weight


def normalize(input: Tensor, p: float = 2.0, dim: int = 1, eps: float = 1e-12) -> Tensor:  # noqa: A002
    return input / norm(input, p, dim, keepdim=True).clamp_min(eps)


def cosine_similarity(x1: Tensor, x2: Tensor, dim: int = 1, eps: float = 1e-8) -> Tensor:
    return (normalize(x1, dim=dim, eps=eps) * normalize(x2, dim=dim, eps=eps)).sum(dim)


def scaled_dot_product_attention(query: Tensor, key: Tensor, value: Tensor, attn_mask: Tensor | None = None,
                                 dropout_p: float = 0.0, is_causal: bool = False) -> Tensor:
    scores = query @ key.transpose(-2, -1) * (1 / math.sqrt(query._a.shape[-1]))
    if is_causal:
        T, S = scores._a.shape[-2:]  # noqa: N806
        scores = scores.masked_fill(wrap(np.triu(np.ones((T, S), bool), 1)), -math.inf)
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, -math.inf) if attn_mask._a.dtype.kind == "b" else scores + attn_mask
    return dropout(softmax(scores, -1), dropout_p) @ value


def _pair(v: Any) -> tuple[int, int]:
    return (int(v[0]), int(v[1])) if isinstance(v, (tuple, list)) else (int(v), int(v))


def conv2d(input: Tensor, weight: Tensor, bias: Tensor | None = None, stride: Any = 1,  # noqa: A002
           padding: Any = 0, dilation: Any = 1, groups: int = 1) -> Tensor:
    if _pair(dilation) != (1, 1) or groups != 1:
        raise NotImplementedError("this torch's conv2d has no dilation or groups")
    x, w = input._a, weight._a
    single = x.ndim == 3
    if single:
        x = x[None]
    if x.ndim != 4:
        raise RuntimeError(f"Expected 3D (unbatched) or 4D (batched) input to conv2d, but got input of size: "
                           f"{list(input._a.shape)}")
    if x.dtype != w.dtype:
        raise RuntimeError(f"Input type ({input.type()}) and weight type ({weight.type()}) should be the same")
    out_c, in_c, kh, kw = w.shape
    if x.shape[1] != in_c:
        raise RuntimeError(f"Given groups=1, weight of size {list(w.shape)}, expected input{list(input._a.shape)} to "
                           f"have {in_c} channels, but got {x.shape[1]} channels instead")
    sh, sw = _pair(stride)
    if padding == "same":
        ph, pw = (kh - 1) // 2, (kw - 1) // 2
    else:
        ph, pw = _pair(0 if padding == "valid" else padding)
    if ph or pw:
        x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    n, _, height, width = x.shape
    if height < kh or width < kw:
        raise RuntimeError(f"Calculated padded input size per channel: ({height} x {width}). Kernel size: ({kh} x "
                           f"{kw}). Kernel size can't be greater than actual input size")
    oh, ow = (height - kh) // sh + 1, (width - kw) // sw + 1
    # Every output pixel sees one patch: lay the patches out as rows, and the
    # convolution is a matrix product.
    rows = _kernels.take_patches(x, (kh, kw), (sh, sw))
    flat = w.reshape(out_c, -1)
    value = _kernels.matmul(rows, flat.T)
    if bias is not None:
        value += bias._a
    value = value.reshape(n, oh, ow, out_c).transpose(0, 3, 1, 2)
    wants_x = needs(input)

    def run(g: ndarray):
        if single:
            g = g[None]
        gr = g.transpose(0, 2, 3, 1).reshape(-1, out_c)
        gw = _kernels.matmul(gr.T, rows).reshape(w.shape)
        gb = gr.sum(axis=0) if bias is not None else None
        if not wants_x:
            return None, gw, gb
        z = _kernels.add_patches(x.shape, _kernels.matmul(gr, flat), (kh, kw), (sh, sw))
        z = z[:, :, ph:height - ph, pw:width - pw]
        return (z[0] if single else z), gw, gb
    return record(wrap(value[0] if single else value, input._bf), (input, weight, bias), run, "ConvolutionBackward0")


def _windows(x: ndarray, kernel_size: Any, stride: Any, padding: Any, fill: float) -> tuple[Any, ...]:
    kh, kw = _pair(kernel_size)
    sh, sw = _pair(kernel_size if stride is None else stride)
    ph, pw = _pair(padding)
    if ph or pw:
        lead = ((0, 0),) * (x.ndim - 2)
        x = np.pad(x, (*lead, (ph, ph), (pw, pw)), constant_values=fill)
    view = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(-2, -1))[..., ::sh, ::sw, :, :]
    return x, view, (kh, kw), (sh, sw), (ph, pw)


def max_pool2d(input: Tensor, kernel_size: Any, stride: Any = None, padding: Any = 0) -> Tensor:  # noqa: A002
    a = input._a
    ph, pw = _pair(padding)
    x = a.reshape(1, *a.shape) if a.ndim == 3 else a
    if ph or pw:
        x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=-math.inf)
    kernel, step = _pair(kernel_size), _pair(kernel_size if stride is None else stride)
    value, places = _kernels.max_pool(x, kernel, step)
    n, c, height, width = x.shape

    def run(g: ndarray):
        z = np.zeros((n * c, height * width), g.dtype)
        at, rows = places.reshape(n * c, -1), g.reshape(n * c, -1)
        if step[0] >= kernel[0] and step[1] >= kernel[1]:
            np.put_along_axis(z, at, rows, 1)   # windows that don't overlap never share a winner
        else:
            np.add.at(z, (np.arange(n * c)[:, None], at), rows)
        z = z.reshape(x.shape)[:, :, ph:height - ph, pw:width - pw]
        return (z.reshape(a.shape),)
    return record(wrap(value.reshape(*a.shape[:-2], *value.shape[2:]), input._bf), (input,), run, "MaxPool2DBackward0")


def avg_pool2d(input: Tensor, kernel_size: Any, stride: Any = None, padding: Any = 0) -> Tensor:  # noqa: A002
    a = input._a
    x, view, (kh, kw), (sh, sw), (ph, pw) = _windows(a, kernel_size, stride, padding, 0)
    value = view.mean(axis=(-2, -1)).astype(a.dtype)

    def run(g: ndarray):
        z = np.zeros_like(x)
        oh, ow = g.shape[-2:]
        for u in range(kh):
            for v in range(kw):
                z[..., u:u + sh * oh:sh, v:v + sw * ow:sw] += g / (kh * kw)
        return (z[..., ph:x.shape[-2] - ph, pw:x.shape[-1] - pw],)
    return record(wrap(value, input._bf), (input,), run, "AvgPool2DBackward0")


def adaptive_avg_pool2d(input: Tensor, output_size: Any) -> Tensor:  # noqa: A002
    oh, ow = _pair(output_size)
    height, width = input._a.shape[-2:]
    if height % oh or width % ow:
        raise NotImplementedError("this torch's adaptive_avg_pool2d needs sizes that divide evenly")
    return avg_pool2d(input, (height // oh, width // ow))


def pad(input: Tensor, pad: Any, mode: str = "constant", value: float = 0) -> Tensor:  # noqa: A002
    if mode != "constant":
        raise NotImplementedError("this torch's pad only does mode='constant'")
    a = input._a
    widths = [(0, 0)] * a.ndim
    for i in range(len(pad) // 2):
        widths[a.ndim - 1 - i] = (pad[2 * i], pad[2 * i + 1])
    inner = tuple(slice(lo, lo + n) for (lo, _), n in zip(widths, a.shape))
    if any(w < 0 for pair in widths for w in pair):
        raise NotImplementedError("this torch's pad can't crop; slice the tensor instead")
    return record(wrap(np.pad(a, widths, constant_values=value), input._bf), (input,), lambda g: (g[inner],),
                  "ConstantPadNdBackward0")


# ---- losses -----------------------------------------------------------------------------------

def _reduce(loss: Tensor, reduction: str) -> Tensor:
    if reduction == "none":
        return loss
    if reduction not in ("mean", "sum"):
        raise ValueError(f"{reduction} is not a valid value for reduction")
    return loss.mean() if reduction == "mean" else loss.sum()


def cross_entropy(input: Tensor, target: Tensor, weight: Tensor | None = None, size_average: Any = None,  # noqa: A002
                  ignore_index: int = -100, reduce: Any = None, reduction: str = "mean",
                  label_smoothing: float = 0.0) -> Tensor:
    a, y = input._a, target._a
    if y.dtype.kind == "f":  # class probabilities
        return _reduce(-(target * log_softmax(input, 1 if a.ndim > 1 else 0)).sum(1 if a.ndim > 1 else 0), reduction)
    if weight is not None or label_smoothing:
        return _weighted_cross_entropy(input, target, weight, ignore_index, reduction, label_smoothing)
    if a.ndim > 2:  # (N, C, d1, …) with targets (N, d1, …)
        moved = input.movedim(1, -1)
        out = cross_entropy(moved.reshape(-1, a.shape[1]), target.reshape(-1), None, None, ignore_index, None, reduction)
        return out.reshape(y.shape) if reduction == "none" else out
    rows, labels = (a[None], y.reshape(1)) if a.ndim == 1 else (a, y)
    if labels.shape != rows.shape[:1]:
        raise ValueError(f"Expected input batch_size ({rows.shape[0]}) to match target batch_size ({labels.shape[0]}).")
    n, classes = rows.shape
    counted = labels != ignore_index
    whole = bool(counted.all())
    if labels.size and (labels[counted].min(initial=0) < 0 or labels[counted].max(initial=0) >= classes):
        bad = labels[counted & ((labels < 0) | (labels >= classes))][0]
        raise IndexError(f"Target {bad} is out of bounds.")
    picks = labels if whole else np.where(counted, labels, 0)
    index = np.arange(n)
    shifted = rows - rows.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    total = e.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        losses = np.log(total[:, 0]) - shifted[index, picks]
    if not whole:
        losses = np.where(counted, losses, 0).astype(rows.dtype)
    count = n if whole else int(counted.sum())
    if reduction == "none":
        value: Any = losses.reshape(y.shape)
    elif reduction == "sum":
        value = losses.sum()
    elif reduction == "mean":
        with np.errstate(divide="ignore", invalid="ignore"):
            value = np.true_divide(losses.sum(), count).astype(rows.dtype)
    else:
        raise ValueError(f"{reduction} is not a valid value for reduction")

    def run(g: ndarray):
        d = e / total
        d[index, picks] -= 1
        if reduction == "none":
            d *= g.reshape(-1, 1)
        else:
            d *= g / count if reduction == "mean" else g
        if not whole:
            d[~counted] = 0
        return (d.reshape(a.shape),)
    return record(wrap(value, input._bf), (input,), run, "NllLossBackward0")


def _weighted_cross_entropy(input: Tensor, target: Tensor, weight: Tensor | None, ignore_index: int,  # noqa: A002
                            reduction: str, smoothing: float) -> Tensor:
    logp = log_softmax(input, 1)
    keep = target._a != ignore_index
    safe = wrap(np.where(keep, target._a, 0))
    w = weight._a[safe._a] * keep if weight is not None else keep.astype(input._a.dtype)
    loss = -logp.gather(1, safe.unsqueeze(1)).squeeze(1) * (1 - smoothing)
    if smoothing:
        loss = loss - logp.mean(1) * smoothing
    loss = loss * wrap(w.astype(input._a.dtype))
    return loss if reduction == "none" else loss.sum() if reduction == "sum" else loss.sum() / float(w.sum())


def nll_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:  # noqa: A002
    return _reduce(-input.gather(1, target.unsqueeze(1)).squeeze(1), reduction)


def mse_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:  # noqa: A002
    return _reduce((input - target) ** 2, reduction)


def l1_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:  # noqa: A002
    return _reduce((input - target).abs(), reduction)


def smooth_l1_loss(input: Tensor, target: Tensor, reduction: str = "mean", beta: float = 1.0) -> Tensor:  # noqa: A002
    d = (input - target).abs()
    return _reduce(where(d < beta, 0.5 * d * d / beta, d - 0.5 * beta), reduction)


def binary_cross_entropy_with_logits(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:  # noqa: A002
    return _reduce(-(target * logsigmoid(input) + (1 - target) * logsigmoid(-input)), reduction)


def binary_cross_entropy(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:  # noqa: A002
    return _reduce(-(target * input.log().clamp_min(-100) + (1 - target) * (1 - input).log().clamp_min(-100)),
                   reduction)


def kl_div(input: Tensor, target: Tensor, reduction: str = "mean", log_target: bool = False) -> Tensor:  # noqa: A002
    if log_target:
        loss = target.exp() * (target - input)
    else:
        t = target._a
        logs = wrap(np.log(np.where(t > 0, t, 1)).astype(t.dtype))
        loss = target * (logs - input)
    if reduction == "batchmean":
        return loss.sum() / input._a.shape[0]
    return _reduce(loss, reduction)


__all__ = ["array_of", "clamp", "maximum", "mean", "one_dim", "sum"]
