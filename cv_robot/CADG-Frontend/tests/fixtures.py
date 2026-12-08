"""Deterministic synthetic fixtures, not training or scene-derived evidence."""
from dataclasses import asdict
import hashlib
import json
import numpy as np


def oracle():
    from cadg_phase1.gat import FrozenDualHeadGAT
    obj = FrozenDualHeadGAT.__new__(FrozenDualHeadGAT)
    obj.input_dimension = 24
    obj.source_names = ["last_frame_projection", "map_projection", "descriptor", "bootstrap", "unknown"]
    rng = np.random.default_rng(90)
    obj.matrices = {"input_mean": rng.normal(size=24).astype(np.float32),
        "input_std": rng.uniform(.1, 2, size=24).astype(np.float32),
        "node_input_mean": np.zeros(5,np.float32), "node_input_std": np.ones(5,np.float32)}
    return obj


def groups(count=400, size=None, invalid=True):
    from cadg_phase1.types import Candidate
    rng = np.random.default_rng(20261001)
    answer = []
    for i in range(count):
        n = i % 6 if size is None else size
        row = []
        for j in range(n):
            reprojection = float(rng.uniform(0, 60))
            depth = float(rng.uniform(0, .1))
            if invalid:
                reprojection = float(rng.choice([-1., -0., .001, 50., 100., np.nan, np.inf]))
                depth = float(rng.choice([-1., -0., .0001, 2., 3., np.nan, np.inf]))
            row.append(Candidate(i, int(rng.integers(-5, 256)), reprojection, depth,
                j % 4, float(rng.uniform(-720,720)), int(rng.integers(-2,300)), j,
                float(rng.uniform(0,640)), float(rng.uniform(0,480)), .6, n,
                ["last_frame_projection","map_projection","descriptor","bootstrap","unknown","other"][j%6]))
        answer.append(row)
    return answer


def identical(a, b):
    if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
        raise AssertionError("Bitwise array mismatch (no tolerance allowed)")


def fixture_hash(values):
    return hashlib.sha256(json.dumps([[asdict(c) for c in g] for g in values],
        sort_keys=True, separators=(",", ":"), allow_nan=True).encode()).hexdigest()
