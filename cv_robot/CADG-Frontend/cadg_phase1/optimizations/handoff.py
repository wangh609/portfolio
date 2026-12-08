"""Explicit per-call common inputs. No cache, fingerprints or model-state reuse.

The pinned source tracker never mutates Candidate fields between its two heads.
Identity/order checks enforce that the selected rows refer to those same objects.
Arrays are owned snapshots, not a live view of mutable Candidate fields. Consumers
must only read them (tested at the actual model boundary); NumPy write flags stay
enabled because torch.from_numpy does not support read-only storage safely.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
import sys
import numpy as np

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class FrameInputs:
    oracle: object
    frame_token: object
    row_by_feature: dict
    members: tuple
    edge: np.ndarray
    valid: np.ndarray
    baseline: np.ndarray

    @classmethod
    def create(cls, oracle, frame_token, candidates, grouped, edge, valid, baseline):
        if frame_token is None:
            raise ValueError("Explicit frame token required")
        keys = list(grouped)
        members = tuple(tuple(candidates[i] for i in grouped[key]) for key in keys)
        return cls(oracle, frame_token, {key: row for row, key in enumerate(keys)},
                   members, edge, valid, baseline)

    @classmethod
    def empty(cls, oracle, frame_token):
        return cls.create(oracle, frame_token, [], {},
                          np.zeros((0, 5, 24), np.float32), np.zeros((0, 5), bool),
                          np.full((0, 5), .5, np.float32))

    def select(self, oracle, frame_token, group_ids, candidate_groups):
        if oracle is not self.oracle or frame_token is not self.frame_token:
            raise ValueError("Cross-frame or different-oracle handoff rejected")
        if group_ids is None or len(group_ids) != len(candidate_groups):
            raise ValueError("Explicit group IDs must match the dynamic batch")
        if len(set(group_ids)) != len(group_ids):
            raise ValueError("Duplicate group IDs")
        rows = []
        for key, group in zip(group_ids, candidate_groups):
            if key not in self.row_by_feature:
                raise ValueError("Unknown group ID")
            row = self.row_by_feature[key]
            expected = self.members[row]
            if len(group) != len(expected) or any(a is not b for a, b in zip(group, expected)):
                raise ValueError("Candidate membership/order changed")
            rows.append(row)
        # Common path: no array copy. Filtering/reordering: explicit bitwise gather.
        if rows == list(range(len(self.members))):
            return self.edge, self.valid, self.baseline
        indices = np.asarray(rows, dtype=np.intp)
        return self.edge[indices], self.valid[indices], self.baseline[indices]


def _method(instance, original_name, patch_name, function_name):
    original = getattr(type(instance), original_name)
    namespace = dict(original.__globals__)
    namespace.update(FrameInputs=FrameInputs,
                     _dynamic_module=sys.modules['cadg_phase1.dynamic_head_v3_runtime'])
    path = HERE / 'runtime_patch' / patch_name
    exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec'), namespace)
    return MethodType(namespace[function_name], instance)


@contextmanager
def applied(tracker):
    """Instance-only adapters, frame pack lives solely on the process() stack."""
    adapter, dynamic = tracker.gat, tracker.dynamic_head_v2
    if dynamic is None or dynamic.feature_oracle is not adapter:
        raise ValueError("Expected one common feature oracle and a dynamic runtime")
    if hasattr(adapter, 'compute_shared'):
        raise RuntimeError("Nested handoff installation rejected")
    patches = [
        (adapter, 'compute_shared', _method(adapter, 'compute', 'association.py', 'compute_shared')),
        (dynamic, 'infer', _method(dynamic, 'infer', 'dynamic.py', 'infer')),
        (tracker, 'process', _method(tracker, 'process', 'tracker.py', 'process')),
    ]
    restores = []
    try:
        for obj, name, value in patches:
            restores.append((obj, name, name in obj.__dict__, obj.__dict__.get(name)))
            setattr(obj, name, value)
        yield
    finally:
        for obj, name, existed, value in reversed(restores):
            if existed:
                setattr(obj, name, value)
            else:
                delattr(obj, name)
