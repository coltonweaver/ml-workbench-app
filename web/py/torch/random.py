"""``torch.random``: seeding the default generator."""

from ._random import DEFAULT_SEED, default_generator, get_rng_state, initial_seed, manual_seed, seed, set_rng_state

__all__ = ["DEFAULT_SEED", "default_generator", "get_rng_state", "initial_seed", "manual_seed", "seed", "set_rng_state"]
