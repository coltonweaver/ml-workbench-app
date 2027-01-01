"""Trained models that later lessons pick up again.

On the Mac, the kernel and the learner's files outlive a lesson. A page is
closed and reopened all the time, so a lesson that studies a model from an
earlier one asks for it here.

The Shakespeare GPT comes trained: ``web/models/train_gpt.py`` gave it ten times
the steps that lesson 3.8 has patience for. The small ones are trained with the
learner's own code the first time, and saved next to it.
"""

from __future__ import annotations

import base64
import json
import os
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from . import show_training
from .data import shapes

__all__ = ["repeats_gpt", "shakespeare_gpt", "shakespeare_sae", "shape_cnn"]

_GPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "shakespeare_gpt.txt")


def shakespeare_gpt() -> Any:
    """Your TorchGPT class from lesson 3.8 with its default sizes, holding
    weights that were trained on Shakespeare for 6,000 steps."""
    from m03.torch_gpt import TorchGPT
    with open(_GPT) as f:
        about, weights = json.loads(f.readline()), f.readline()
    flat = np.frombuffer(base64.b64decode(weights), dtype="<f2").astype(np.float32)
    state, at = {}, 0
    for name, shape in about["shapes"].items():
        size = int(np.prod(shape))
        state[name] = torch.from_numpy(flat[at:at + size].reshape(shape).copy())
        at += size
    vocab, block = about["shapes"]["wte.weight"][0], about["shapes"]["wpe.weight"][0]
    model = TorchGPT(vocab, block)
    model.load_state_dict(state)
    model.eval()
    return model


def _load_or_train(path: str, model: Any, what: str, train: Callable[[Any, Callable[..., None]], None]) -> Any:
    try:
        model.load_state_dict(torch.load(path))
    except (OSError, KeyError, RuntimeError, ValueError, TypeError, EOFError, pickle.UnpicklingError):
        # Missing, or saved from a model of another shape.
        print(f"Training {what}. It's saved as {path} for next time.")
        dash = show_training(title=what[0].upper() + what[1:])
        train(model, lambda step, loss, *_: dash.log(step, loss))
        dash.done()
        torch.save(model.state_dict(), path)
    model.eval()
    return model


def shape_cnn(path: str = "shapes.pt") -> Any:
    """Your CNN from lesson 4.3, trained on the shapes."""
    from m04.cnn import ShapeCNN, train_cnn

    def train(model: Any, log: Callable[..., None]) -> None:
        train_cnn(model, *shapes(3000), steps=400, log=log)

    return _load_or_train(path, ShapeCNN(6), "your CNN from lesson 4.3", train)


def repeats_gpt(path: str = "repeats.pt") -> Any:
    """The two-layer transformer from lesson 5.4, trained on repeated text."""
    from m03.torch_gpt import TorchGPT
    from m05.induction import train_on_repeats
    return _load_or_train(path, TorchGPT(32, 24, n_embd=32, n_head=2, n_layer=2),
                          "your transformer from lesson 5.4",
                          lambda m, log: train_on_repeats(m, 1000, vocab=32, max_half=12, log=log))


def shakespeare_sae(model: Any, idx: Any, path: str = "sae.pt") -> Any:
    """Your sparse autoencoder from lesson 5.6, on layer 0 of the GPT."""
    from m05.sae import SAE, residual_activations, train_sae
    d = model.lm_head.weight.shape[1]

    def train(sae: Any, log: Callable[..., None]) -> None:
        train_sae(sae, residual_activations(model, idx, layer=0), steps=2000, l1=0.1, log=log)

    return _load_or_train(path, SAE(d, 8 * d), "your sparse autoencoder from lesson 5.6", train)
