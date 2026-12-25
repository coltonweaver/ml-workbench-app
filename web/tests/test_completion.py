"""python -m pytest web/tests/test_completion.py   (needs NumPy)"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from workbench_runner import completion  # noqa: E402

ENGINE = '''
import numpy as np
from m02.tensor import Tensor

class Value:
    """One number that remembers how it was made."""
    count = 0

    def __init__(self, data, _prev=(), _op=""):
        self.data = data
        self.grad = 0.0

    def backward(self, retain=False):
        """Fill in every grad."""
        topo = []
        self.

def slope(f, x, h=1e-4, *, sides=2):
    """The slope of f at x."""
    out = np.zeros((3, 4))
    v = Value(2.0)
    t = Tensor([1.0])
    CURSOR
    return out
'''


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    (tmp_path / "m02").mkdir()
    (tmp_path / "m02" / "tensor.py").write_text(
        "class Tensor:\n    def __init__(self, data):\n        self.data = data\n        self.shape = data.shape\n"
        "    def item(self):\n        return 1\n\ndef unbroadcast(grad, shape):\n    pass\n")
    monkeypatch.setattr(completion, "WORKSPACE", str(tmp_path))
    completion._last_good.clear()


def ask(typed, source=ENGINE):
    """Types something where the source says CURSOR."""
    before, after = source.replace("self.\n", "pass\n").split("CURSOR")
    text = before + typed
    return completion.complete(text + after, text.count("\n") + 1, len(text.split("\n")[-1]), "m01/x.py")


def names(answer):
    return [c["name"] for c in answer["completions"]]


def test_locals_come_first():
    assert names(ask("o"))[0] == "out"
    assert names(ask("s"))[:2] == ["sides", "slope"]


def test_functions_have_signatures_and_docs():
    first = next(c for c in ask("slo")["completions"] if c["name"] == "slope")
    assert first["signature"] == "slope(f, x, h=0.0001, *, sides=2)"
    assert first["doc"] == "The slope of f at x."
    assert first["complete"] == "pe"
    value = next(c for c in ask("Val")["completions"] if c["name"] == "Value")
    assert value["signature"] == "Value(data, _prev=(), _op='')" and value["type"] == "class"


def test_modules():
    assert {"arange", "argmax", "array"} <= set(names(ask("np.ar")))
    assert "default_rng" in names(ask("np.random.def"))
    arange = next(c for c in ask("np.aran")["completions"] if c["name"] == "arange")
    assert arange["signature"].startswith("arange(")


def test_what_calls_return():
    assert "reshape" in names(ask("out.resh"))
    assert "reshape" in names(ask("(out + 1).resh"))
    assert "astype" in names(ask("np.ones(3).ast"))
    assert names(ask("v.")) == ["backward", "count", "data", "grad"]
    assert names(ask("t.")) == ["data", "item", "shape"]
    assert "upper" in names(ask("'abc'.up"))


def test_self():
    source = ENGINE.replace("CURSOR", "pass").replace("self.\n", "CURSOR\n")
    assert names(ask("self.", source)) == ["backward", "count", "data", "grad"]


def test_imports_from_the_learners_files():
    assert names(ask("from m02.tensor import un")) == ["unbroadcast"]


def test_unknown_types_offer_what_the_file_uses():
    source = "def f(x):\n    a = x.shape\n    b = x.weight\n    CURSOR\n"
    assert names(ask("x.", source)) == ["shape", "weight"]


def test_nothing_in_strings_comments_or_new_names():
    assert names(ask("'np.ar")) == []
    assert names(ask("# np.ar")) == []
    assert names(ask("def np")) == []


def test_signature_help():
    s = ask("slope(np.sin, 3, ")["signatures"][0]
    assert (s["name"], s["params"], s["index"]) == ("slope", ["f", "x", "h=0.0001", "*", "sides=2"], 2)
    assert ask("slope(np.sin, sides=")["signatures"][0]["index"] == 4
    assert ask("v.backward(")["signatures"][0]["params"] == ["retain=False"]
    assert ask("np.zeros((3, ")["signatures"] == []
    assert ask("np.zeros((3, 4), ")["signatures"][0]["params"][0] == "shape"
    assert ask("Value(1.0, ")["signatures"][0]["index"] == 1


def test_live_names_of_a_scratch_cell():
    answer = completion.complete("losses.ap", 1, 9, None, {"losses": [1.0]})
    assert names(answer) == ["append"]
