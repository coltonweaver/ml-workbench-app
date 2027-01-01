"""``torch.distributed`` for ranks that take turns in one interpreter.

``workbench.dist.launch`` starts the ranks. Messages behave as they do with
gloo: ``send`` waits until the other side is receiving, so a ring of ``send``
calls deadlocks here too. Collectives are built from the same messages, and
``World`` keeps a clock per rank for what the traffic would cost on a real
network.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .._steps import Steps, call, pausable
from .._tensor import Tensor

_here: tuple[World, int] | None = None   # the world, and which rank is running


class ReduceOp:
    SUM, AVG, PRODUCT, MIN, MAX = "sum", "avg", "product", "min", "max"


_COMBINE: dict[str, Callable[..., np.ndarray]] = {
    ReduceOp.SUM: np.add, ReduceOp.AVG: np.add, ReduceOp.PRODUCT: np.multiply, ReduceOp.MIN: np.minimum,
    ReduceOp.MAX: np.maximum}


class Work:
    """A send or a receive under way."""

    def __init__(self, world: World, rank: int, peer: int | None, tag: Any, array: np.ndarray, reason: str) -> None:
        self._world, self._rank, self._peer, self._tag = world, rank, peer, tag
        self._array, self._reason = array, reason
        self._ready_at = world.clock[rank]
        self._done = False

    def is_completed(self) -> bool:
        return self._done

    @pausable
    def wait(self, timeout: Any = None) -> Steps:
        while not self._done:
            yield self._reason
        clock = self._world.clock
        clock[self._rank] = max(clock[self._rank], self._ready_at)
        return True


class World:
    """Everything the ranks share: messages on their way, and the network's bill."""

    latency = 5e-6     # seconds before the first byte arrives
    bandwidth = 10e9   # bytes per second, each way, per rank

    def __init__(self, size: int) -> None:
        self.size = size
        self.posted = 0                 # sends and receives so far
        self.sent = [0] * size          # bytes, by rank
        self.clock = [0.0] * size       # seconds, by rank, counting only messages
        self._sending: list[list[Work]] = [[] for _ in range(size)]    # by receiving rank
        self._receiving: list[list[Work]] = [[] for _ in range(size)]
        self._out_busy, self._in_busy = [0.0] * size, [0.0] * size

    def send(self, src: int, dst: int, tag: Any, array: np.ndarray, reason: str) -> Work:
        self.posted += 1
        work = Work(self, src, dst, tag, array.copy(), reason)
        for other in self._receiving[dst]:
            if other._tag == tag and other._peer in (None, src):
                self._receiving[dst].remove(other)
                self._deliver(work, other)
                return work
        self._sending[dst].append(work)
        return work

    def receive(self, dst: int, src: int | None, tag: Any, array: np.ndarray, reason: str) -> Work:
        self.posted += 1
        work = Work(self, dst, src, tag, array, reason)
        for other in self._sending[dst]:
            if other._tag == tag and src in (None, other._rank):
                self._sending[dst].remove(other)
                self._deliver(other, work)
                return work
        self._receiving[dst].append(work)
        return work

    def _deliver(self, sent: Work, into: Work) -> None:
        data, buffer = sent._array, into._array
        src, dst = sent._rank, into._rank
        if data.size != buffer.size or data.dtype != buffer.dtype:
            raise RuntimeError(f"rank {src} sent {data.size} values of {data.dtype} to rank {dst}, which is receiving "
                               f"into a tensor of {buffer.size} values of {buffer.dtype}")
        buffer[...] = data.reshape(buffer.shape)
        start = max(sent._ready_at, into._ready_at, self._out_busy[src], self._in_busy[dst])
        end = start + self.latency + data.nbytes / self.bandwidth
        self._out_busy[src] = self._in_busy[dst] = sent._ready_at = into._ready_at = end
        self.sent[src] += data.nbytes
        into._peer = src
        sent._done = into._done = True


# ---- the process group ----------------------------------------------------------------

def _world() -> tuple[World, int]:
    if _here is None:
        raise ValueError("Default process group has not been initialized, please make sure to call init_process_group.")
    return _here


def is_available() -> bool:
    return True


def is_initialized() -> bool:
    return _here is not None


def init_process_group(*args: Any, **kwargs: Any) -> None:
    if _here is not None:
        raise ValueError("trying to initialize the default process group twice!")
    raise RuntimeError("a browser tab can't start processes: run your function with workbench.dist.launch, which "
                       "sets up the process group")


def destroy_process_group(group: Any = None) -> None:
    _world()


def new_group(*args: Any, **kwargs: Any) -> None:
    raise NotImplementedError("this torch.distributed has one group: every rank")


def get_rank(group: Any = None) -> int:
    return _world()[1]


def get_world_size(group: Any = None) -> int:
    return _world()[0].size


def get_backend(group: Any = None) -> str:
    _world()
    return "gloo"


# ---- one rank to another ----------------------------------------------------------------

def _peer(rank: int | None, me: int, size: int, role: str) -> int:
    if rank is None or not 0 <= rank < size:
        raise ValueError(f"Invalid {role} rank: {rank} is not one of the {size} ranks")
    if rank == me:
        raise ValueError(f"Invalid {role} rank: {role} rank should not be the same as the rank of the current process.")
    return int(rank)


def isend(tensor: Tensor, dst: int | None = None, group: Any = None, tag: int = 0) -> Work:
    world, me = _world()
    dst = _peer(dst, me, world.size, "destination")
    return world.send(me, dst, tag, tensor._a, f"rank {me} is sending to rank {dst}")


def irecv(tensor: Tensor, src: int | None = None, group: Any = None, tag: int = 0) -> Work:
    world, me = _world()
    if src is not None:
        src = _peer(src, me, world.size, "source")
    return world.receive(me, src, tag, tensor._a, f"rank {me} is receiving from {'any rank' if src is None else f'rank {src}'}")


@pausable
def send(tensor: Tensor, dst: int | None = None, group: Any = None, tag: int = 0) -> Steps:
    yield from call(isend(tensor, dst, group, tag).wait)


@pausable
def recv(tensor: Tensor, src: int | None = None, group: Any = None, tag: int = 0) -> Steps:
    work = irecv(tensor, src, group, tag)
    yield from call(work.wait)
    return work._peer


# ---- everyone at once ----------------------------------------------------------------------

class _Collective:
    """One rank's side of a collective: messages under a tag of their own."""

    def __init__(self, name: str) -> None:
        self.world, self.me = _world()
        self.size, self.name = self.world.size, name

    def send(self, dst: int, array: np.ndarray) -> Work:
        return self.world.send(self.me, dst, self.name, array, f"rank {self.me} is in {self.name}, waiting for rank {dst}")

    def receive(self, src: int, into: np.ndarray) -> Work:
        return self.world.receive(self.me, src, self.name, into, f"rank {self.me} is in {self.name}, waiting for rank {src}")

    def pass_around(self, chunks: list[np.ndarray], offset: int, combine: Callable[..., np.ndarray] | None) -> Steps:
        """N − 1 steps around the ring: send a chunk right, take one from the left."""
        right, left = (self.me + 1) % self.size, (self.me - 1) % self.size
        for step in range(self.size - 1):
            out, into = chunks[(self.me - offset - step) % self.size], chunks[(self.me - offset - step - 1) % self.size]
            got = np.empty_like(into)
            sending = self.send(right, out)
            yield from call(self.receive(left, got).wait)
            yield from call(sending.wait)
            into[...] = got if combine is None else combine(into, got)


class _Later:
    """What ``async_op=True`` returns: the collective runs when it's waited for."""

    def __init__(self, steps: Steps) -> None:
        self._steps, self._done = steps, False

    def is_completed(self) -> bool:
        return self._done

    @pausable
    def wait(self, timeout: Any = None) -> Steps:
        if not self._done:
            yield from self._steps
            self._done = True
        return True


def _collective(steps: Callable[..., Steps]) -> Callable[..., Any]:
    def run(*args: Any, async_op: bool = False, **kwargs: Any) -> Steps:
        work = _Later(steps(_Collective(steps.__name__), *args, **kwargs))
        if async_op:
            return work
        yield from call(work.wait)
        return None
    run.__name__ = run.__qualname__ = steps.__name__
    run.__doc__ = steps.__doc__
    return pausable(run)


@_collective
def all_reduce(on: _Collective, tensor: Tensor, op: str = ReduceOp.SUM, group: Any = None) -> Steps:
    """In place: every rank ends with the total, by the ring algorithm."""
    total = tensor._a.reshape(-1).copy()
    chunks = np.array_split(total, on.size)
    yield from on.pass_around(chunks, 1, _COMBINE[op])
    yield from on.pass_around(chunks, 0, None)
    if op == ReduceOp.AVG:
        total = total / on.size
    tensor._a[...] = total.reshape(tensor._a.shape)


@_collective
def reduce_scatter_tensor(on: _Collective, output: Tensor, input: Tensor, op: str = ReduceOp.SUM,  # noqa: A002
                          group: Any = None) -> Steps:
    """Rank r ends with the total of the r-th of ``input``'s equal parts."""
    chunks = list(input._a.copy().reshape(on.size, -1))
    yield from on.pass_around(chunks, 1, _COMBINE[op])
    mine = chunks[on.me] / on.size if op == ReduceOp.AVG else chunks[on.me]
    output._a[...] = mine.reshape(output._a.shape)


@_collective
def all_gather_into_tensor(on: _Collective, output_tensor: Tensor, input_tensor: Tensor, group: Any = None) -> Steps:
    """Every rank's ``input_tensor``, in order of rank, in ``output_tensor``."""
    chunks = list(output_tensor._a.reshape(on.size, -1).copy())
    chunks[on.me][...] = input_tensor._a.reshape(-1)
    yield from on.pass_around(chunks, 0, None)
    output_tensor._a[...] = np.stack(chunks).reshape(output_tensor._a.shape)


@_collective
def all_gather(on: _Collective, tensor_list: list[Tensor], tensor: Tensor, group: Any = None) -> Steps:
    chunks = [t._a if i != on.me else tensor._a.copy() for i, t in enumerate(tensor_list)]
    yield from on.pass_around(chunks, 0, None)
    tensor_list[on.me]._a[...] = chunks[on.me]


@_collective
def broadcast(on: _Collective, tensor: Tensor, src: int, group: Any = None) -> Steps:
    if on.me == src:
        for work in [on.send(r, tensor._a) for r in range(on.size) if r != src]:
            yield from call(work.wait)
    else:
        yield from call(on.receive(src, tensor._a).wait)


@_collective
def reduce(on: _Collective, tensor: Tensor, dst: int, op: str = ReduceOp.SUM, group: Any = None) -> Steps:
    if on.me != dst:
        yield from call(on.send(dst, tensor._a).wait)
        return
    total = tensor._a.copy()
    for r in range(on.size):
        if r != dst:
            got = np.empty_like(total)
            yield from call(on.receive(r, got).wait)
            total = _COMBINE[op](total, got)
    tensor._a[...] = total / on.size if op == ReduceOp.AVG else total


@_collective
def gather(on: _Collective, tensor: Tensor, gather_list: list[Tensor] | None = None, dst: int = 0,
           group: Any = None) -> Steps:
    if on.me != dst:
        yield from call(on.send(dst, tensor._a).wait)
        return
    if gather_list is None:
        raise ValueError("Argument ``gather_list`` must be specified on destination rank.")
    for r, into in enumerate(gather_list):
        if r == dst:
            into._a[...] = tensor._a
        else:
            yield from call(on.receive(r, into._a).wait)


@_collective
def scatter(on: _Collective, tensor: Tensor, scatter_list: list[Tensor] | None = None, src: int = 0,
            group: Any = None) -> Steps:
    if on.me != src:
        yield from call(on.receive(src, tensor._a).wait)
        return
    if scatter_list is None:
        raise ValueError("Argument ``scatter_list`` must be specified on source rank.")
    tensor._a[...] = scatter_list[src]._a
    for work in [on.send(r, t._a) for r, t in enumerate(scatter_list) if r != src]:
        yield from call(work.wait)


@_collective
def barrier(on: _Collective, group: Any = None, device_ids: Any = None) -> Steps:
    chunks = list(np.zeros((on.size, 1), np.uint8))
    yield from on.pass_around(chunks, 1, np.add)
    yield from on.pass_around(chunks, 0, None)
