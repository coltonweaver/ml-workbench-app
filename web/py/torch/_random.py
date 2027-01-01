"""Random numbers that follow PyTorch's CPU generator.

The same seed gives the same draws as real PyTorch on a Mac: a Mersenne
Twister, 24 random bits per float32 and 53 per float64, and Box-Muller for
normals. So a seeded lesson trains to nearly the same numbers here.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _dtypes as dt

DEFAULT_SEED = 67280421310721  # what a fresh PyTorch process starts from
_STATE_BYTES = 5056


class Generator:
    def __init__(self, device: Any = "cpu") -> None:
        self._bits = np.random.MT19937()
        self.manual_seed(DEFAULT_SEED)

    # -- seeding and state

    def manual_seed(self, seed: int) -> Generator:
        seed = int(seed)
        self._seed = seed
        self._bits._legacy_seeding(seed & 0xFFFFFFFF)
        self._spare: float | None = None  # the second half of a Box-Muller pair
        return self

    def initial_seed(self) -> int:
        return self._seed

    def seed(self) -> int:
        self.manual_seed(int(np.random.SeedSequence().generate_state(1)[0]))
        return self._seed

    def get_state(self) -> Any:
        from ._tensor import wrap
        state = self._bits.state["state"]
        raw = np.zeros(_STATE_BYTES, np.uint8)
        words = np.concatenate([state["key"].astype(np.uint32), np.array([state["pos"]], np.uint32)])
        raw[:words.nbytes] = np.frombuffer(words.tobytes(), np.uint8)
        spare = np.array([self._spare is not None, self._spare or 0.0], np.float64)
        raw[-16:] = np.frombuffer(spare.tobytes(), np.uint8)
        return wrap(raw)

    def set_state(self, new_state: Any) -> Generator:
        raw = new_state._a
        words = np.frombuffer(raw[:625 * 4].tobytes(), np.uint32)
        self._bits.state = {"bit_generator": "MT19937", "state": {"key": words[:624].copy(), "pos": int(words[624])}}
        has, spare = np.frombuffer(raw[-16:].tobytes(), np.float64)
        self._spare = float(spare) if has else None
        return self

    # -- draws

    def _raw(self, n: int) -> np.ndarray:
        """n 32-bit draws."""
        return self._bits.random_raw(n)

    def _raw64(self, n: int) -> np.ndarray:
        pairs = self._raw(2 * n).astype(np.uint64).reshape(n, 2)
        return (pairs[:, 0] << np.uint64(32)) | pairs[:, 1]

    def _unit(self, n: int, kind: np.dtype) -> np.ndarray:
        """Uniform on [0, 1) in the given precision."""
        if kind == dt.F64:
            return (self._raw64(n) & np.uint64((1 << 53) - 1)).astype(np.float64) * 2.0 ** -53
        return ((self._raw(n) & np.uint64((1 << 24) - 1)).astype(np.float32) * np.float32(2.0 ** -24))

    def uniform(self, shape: tuple[int, ...], kind: Any = dt.F32, low: float = 0.0, high: float = 1.0) -> np.ndarray:
        n = math.prod(shape)
        u = self._unit(n, kind)
        if (low, high) != (0.0, 1.0):
            u = u * (high - low) + low
        return u.reshape(shape)

    def _one_normal(self) -> float:
        if self._spare is not None:
            z, self._spare = self._spare, None
            return z
        u1, u2 = self._unit(2, dt.F64).tolist()
        r, theta = math.sqrt(-2.0 * math.log1p(-u2)), 2.0 * math.pi * u1
        self._spare = r * math.sin(theta)
        return r * math.cos(theta)

    def normal(self, shape: tuple[int, ...], kind: Any = dt.F32) -> np.ndarray:
        n = math.prod(shape)
        if n < 16:
            return np.array([self._one_normal() for _ in range(n)], np.float64).astype(kind).reshape(shape)
        u = self._unit(n, kind)
        blocks = n // 16
        out = np.empty(n, u.dtype)
        out[:blocks * 16] = _box_muller(u[:blocks * 16])
        if n % 16:
            # The last 16 values are drawn again, overlapping the last full block.
            out[-16:] = _box_muller(self._unit(16, kind))
        return out.reshape(shape).astype(kind, copy=False)

    def integers(self, low: int, high: int, shape: tuple[int, ...]) -> np.ndarray:
        n, span = math.prod(shape), high - low
        if span <= 0:
            raise RuntimeError(f"random_ expects 'from' to be less than 'to', but got from={low} >= to={high}")
        raw = self._raw64(n) if span >= 1 << 32 else self._raw(n)
        return ((raw % np.uint64(span)).astype(np.int64) + low).reshape(shape)

    def permutation(self, n: int) -> np.ndarray:
        order = list(range(n))
        for i, z in enumerate(self._raw(max(n - 1, 0)).tolist()):
            j = i + z % (n - i)
            order[i], order[j] = order[j], order[i]
        return np.array(order, np.int64)

    def exponential(self, shape: tuple[int, ...], lambd: float = 1.0) -> np.ndarray:
        return (-np.log1p(-self._unit(math.prod(shape), dt.F64)) / lambd).reshape(shape)

    def multinomial(self, p: np.ndarray, num_samples: int, replacement: bool) -> np.ndarray:
        """Indices for each row of ``p`` (weights, not necessarily summing to 1)."""
        if num_samples == 1 or not replacement:
            # The largest p / Exp(1) is a draw from p; the top k are k draws
            # without replacement.
            q = self.exponential(p.shape).astype(p.dtype)
            with np.errstate(divide="ignore", invalid="ignore"):
                keys = p / q
            if num_samples == 1:
                return np.argmax(keys, axis=-1, keepdims=True).astype(np.int64)
            return np.argsort(-keys, axis=-1, kind="stable")[..., :num_samples].astype(np.int64)
        totals = np.cumsum(p.astype(np.float64), axis=-1)
        totals /= totals[..., -1:]
        u = self._unit(p.shape[0] * num_samples, dt.F64).reshape(p.shape[0], num_samples)
        return np.stack([np.searchsorted(c, row, side="left") for c, row in zip(totals, u)]).astype(np.int64)


def _box_muller(u: np.ndarray) -> np.ndarray:
    """PyTorch fills 16 at a time: uniforms j and j + 8 make normals j and j + 8."""
    u = u.reshape(-1, 2, 8)
    radius = np.sqrt(-2 * np.log(1 - u[:, 0]))
    theta = u.dtype.type(2 * math.pi) * u[:, 1]
    return np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1).reshape(-1)


default_generator = Generator()


def manual_seed(seed: int) -> Generator:
    return default_generator.manual_seed(seed)


def seed() -> int:
    return default_generator.seed()


def initial_seed() -> int:
    return default_generator.initial_seed()


def get_rng_state() -> Any:
    return default_generator.get_state()


def set_rng_state(new_state: Any) -> None:
    default_generator.set_state(new_state)
