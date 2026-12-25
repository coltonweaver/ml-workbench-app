"""Trains the Shakespeare GPT that modules 5 to 7 study, ahead of time.

    python web/models/train_gpt.py        needs the real PyTorch; about 5 minutes

It's the TorchGPT of lesson 3.8 with its default sizes. A phone manages a few
hundred steps in a lesson; this one gets thousands, with a learning rate that
decays, so there's more structure inside to find. It never sees the last
part of the text (from character 900,000), which lessons 6.5 and 7.3 use for
validation. The result is committed, in float16.
"""

from __future__ import annotations

import base64
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "py" / "workbench" / "data" / "shakespeare_gpt.txt"
STEPS, BATCH, LR, TRAIN = 6000, 64, 3e-3, 900_000


def solution(module: str, name: str) -> dict:
    """The definitions in a reference solution."""
    folder = next((ROOT / "content").glob(f"{module}-*"))
    scope: dict = {"__name__": name}
    exec(compile((folder / "solutions" / f"{name}.py").read_text(), name, "exec"), scope)
    return scope


def batch(data: torch.Tensor, size: int, length: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.as_tensor(rng.integers(0, len(data) - length - 1, size=size))
    rows = data[starts[:, None] + torch.arange(length + 1)]
    return rows[:, :-1], rows[:, 1:]


def shakespeare() -> tuple[torch.Tensor, list[str]]:
    text = (ROOT / "python" / "workbench" / "data" / "shakespeare.txt").read_text()
    stoi, itos = solution("m03", "train")["build_char_vocab"](text)
    return torch.tensor([stoi[c] for c in text]), itos


def main() -> None:
    data, itos = shakespeare()
    train, val = data[:TRAIN], data[TRAIN:]
    torch.manual_seed(0)
    model = solution("m03", "torch_gpt")["TorchGPT"](len(itos), 64)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    rng = np.random.default_rng(0)
    began = time.time()
    for step in range(STEPS):
        for group in opt.param_groups:
            group["lr"] = LR * min(1, (step + 1) / 100) * (0.05 + 0.95 * (1 + math.cos(math.pi * step / STEPS)) / 2)
        _, loss = model(*batch(train, BATCH, 64, rng))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 500 == 499 or step == 0:
            with torch.no_grad():
                held_out = model(*batch(val, 512, 64, np.random.default_rng(1)))[1]
            print(f"step {step + 1}: train {loss:.3f}, held out {held_out:.3f}, {time.time() - began:.0f} s", flush=True)
    even_out(model, batch(train, 256, 64, np.random.default_rng(2))[0])
    with torch.no_grad():
        print(f"held out after scaling {model(*batch(val, 512, 64, np.random.default_rng(1)))[1]:.3f}")
    write(model.state_dict(), {"steps": STEPS, "held_out_loss": round(float(held_out), 3)})


@torch.no_grad()
def even_out(model: torch.nn.Module, idx: torch.Tensor) -> None:
    """Scales the residual stream so that its entries are about 1 in size.

    Everything that reads the stream goes through a layer norm, so this
    changes nothing about what the model computes. Long training makes the
    stream large, though, and lesson 5.6's sparse autoencoder has a penalty
    whose strength depends on it."""
    stream = {}
    hook = model.blocks[0].register_forward_hook(lambda _m, _i, out: stream.update(out=out))
    model(idx)
    hook.remove()
    size = stream["out"].pow(2).mean().sqrt()
    writers = [model.wte.weight, model.wpe.weight]
    for block in model.blocks:
        writers += [block.attn.o.weight, block.mlp.proj.weight, block.mlp.proj.bias]
    for w in writers:
        w /= size


def write(state: dict[str, torch.Tensor], about: dict) -> None:
    header = {**about, "shapes": {name: list(t.shape) for name, t in state.items()}}
    flat = np.concatenate([t.numpy().ravel() for t in state.values()]).astype("<f2")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(header) + "\n" + base64.b64encode(flat.tobytes()).decode() + "\n")
    print(f"{OUT.relative_to(ROOT)}: {flat.size:,} weights, {OUT.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    sys.exit(main())
