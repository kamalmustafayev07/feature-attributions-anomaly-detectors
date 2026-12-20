"""All random numbers come from the one seed in the config.

Each part of the project gets its own seed from it, so we get the same results every time.
"""

from __future__ import annotations

import zlib

import numpy as np


def _key_to_int(key: int | str) -> int:
    if isinstance(key, (int, np.integer)):
        return int(key) & 0xFFFFFFFF
    return zlib.crc32(str(key).encode("utf-8")) & 0xFFFFFFFF


def seed_sequence(root_seed: int, *keys: int | str) -> np.random.SeedSequence:
    """Combine the main seed with some names or numbers."""
    return np.random.SeedSequence(int(root_seed), spawn_key=tuple(_key_to_int(k) for k in keys))


def rng(root_seed: int, *keys: int | str) -> np.random.Generator:
    """Random number generator for one part of the project."""
    return np.random.default_rng(seed_sequence(root_seed, *keys))


def int_seed(root_seed: int, *keys: int | str) -> int:
    """The same as a plain number, for libraries that need one."""
    return int(seed_sequence(root_seed, *keys).generate_state(1, dtype=np.uint32)[0])


def spawn_seeds(root_seed: int, n: int, *keys: int | str) -> list[int]:
    """Several different seeds at once."""
    children = seed_sequence(root_seed, *keys).spawn(n)
    return [int(c.generate_state(1, dtype=np.uint32)[0]) for c in children]
