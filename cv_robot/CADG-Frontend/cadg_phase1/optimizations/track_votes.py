"""Exact, frame-local pixel lookup for the frozen PODP track-vote method.

The square query is a conservative superset of the original acceptance disk.
Distance arithmetic and accumulation order remain authoritative. No scene,
model, growth, threshold, or cross-frame cache change.
"""
import ast
import copy
from contextlib import contextmanager
import hashlib
import inspect
import math
import textwrap
from types import MethodType

import numpy as np

METHOD_SHA256 = '86914295df2f5dd4978bd19c639321187a93cf9097a147f5dfff132f4d2d898f'
MAX_INDEX_CELLS = 4_000_000  # Scratch-memory guard, not a geometry parameter.


def portable_method_dump(node):
    """Use the common 3.10/3.12 AST schema, rejecting actual generic syntax.

    Python 3.12 adds empty type_params to FunctionDef/ClassDef nodes. Only that
    absent-versus-empty field is normalized. Function bodies, annotations,
    constants, operators and all other fields remain part of the lock.
    """
    node = copy.deepcopy(node)
    for child in ast.walk(node):
        if 'type_params' in child._fields:
            if getattr(child, 'type_params', None) != []:
                raise RuntimeError('Nonempty or invalid type parameters in frozen method')
            child._fields = tuple(field for field in child._fields if field != 'type_params')
    return ast.dump(node, include_attributes=False)


def method_hash(function):
    node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    return hashlib.sha256(portable_method_dump(node).encode()).hexdigest()


def prepare(builder, observations):
    """Return an exact index or None for the unmodified authoritative fallback."""
    if not isinstance(observations, (list, tuple)):
        return None
    try:
        x, y = builder.latest['pixel_x'], builder.latest['pixel_y']
        if (not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray)
            or x.ndim != 1 or y.shape != x.shape or not len(x)
            or x.dtype.kind not in 'ui' or y.dtype.kind not in 'ui'
            or len(builder.latest['primitive_id']) != len(x)):
            return None
        if min(int(x.min()), int(y.min())) < 0 or max(int(x.max()), int(y.max())) > 65535:
            return None
        if not isinstance(builder.config.probability_radius, (int, float, np.integer, np.floating)):
            return None
        radius2 = float(builder.config.probability_radius ** 2)
        if not math.isfinite(radius2) or not 0 <= radius2 <= 65535 ** 2:
            return None
        raw = [np.asarray(o.pixel) for o in observations]
        if any(a.shape != (2,) or a.dtype.kind not in 'iuf' or a.dtype.itemsize > 8 for a in raw):
            return None
        queries = np.asarray(raw, dtype=np.float64)
        if queries.shape != (len(observations), 2) or not np.isfinite(queries).all() or np.any(np.abs(queries) > 1e6):
            return None
        xmin, ymin = int(x.min()), int(y.min())
        width, height = int(x.max()) - xmin + 1, int(y.max()) - ymin + 1
        if width * height > MAX_INDEX_CELLS or len(x) > np.iinfo(np.int32).max:
            return None
        flat = (y.astype(np.int64) - ymin) * width + (x.astype(np.int64) - xmin)
        # Duplicate pixels must retain first-occurrence/NaN semantics of the old
        # global argmin; use the original method for this unusual layout.
        if np.unique(flat).size != len(flat):
            return None
        lookup = np.full(width * height, -1, np.int32)
        lookup[flat] = np.arange(len(flat), dtype=np.int32)
        lookup = lookup.reshape(height, width)
        pixels = np.stack((x, y), axis=1).astype(np.float64)
        by_id = {}
        for primitive in builder.latest_primitives:
            if not isinstance(primitive.primitive_id, (int, np.integer)):
                return None
            by_id.setdefault(primitive.primitive_id, primitive)
        return pixels, queries, lookup, xmin, ymin, radius2, by_id
    except (ValueError, TypeError, AttributeError, OverflowError):
        # No votes/state have been mutated; let the original method determine
        # behavior (including exceptions and partial updates) for unusual input.
        return None


def nearest(index, query):
    pixels, _, lookup, xmin, ymin, radius2, _ = index
    radius = math.sqrt(radius2)
    # An extra integer pixel on every side conservatively covers rounding at
    # the disk boundary. Indexed inputs are bounded to the domain above.
    left = max(0, math.floor(float(query[0]) - radius) - 1 - xmin)
    right = min(lookup.shape[1], math.ceil(float(query[0]) + radius) + 2 - xmin)
    top = max(0, math.floor(float(query[1]) - radius) - 1 - ymin)
    bottom = min(lookup.shape[0], math.ceil(float(query[1]) + radius) + 2 - ymin)
    if left >= right or top >= bottom:
        return None
    candidates = lookup[top:bottom, left:right].ravel()
    # Sorting restores the original global argmin first-index tie rule, not
    # image row order (the original pixel array may be arbitrarily ordered).
    candidates = np.sort(candidates[candidates >= 0])
    if not len(candidates):
        return None
    distances = np.sum((pixels[candidates] - query[None, :]) ** 2, axis=1)
    position = int(np.argmin(distances))
    if distances[position] > radius2:
        return None
    return int(candidates[position])


def attach(builder, observations, original):
    if not observations or not len(builder.latest['primitive_id']):
        return original(observations)
    index = prepare(builder, observations)
    if index is None:
        return original(observations)
    by_id = index[-1]
    for observation, query in zip(observations, index[1]):
        selected = nearest(index, query)
        if selected is None:
            continue
        primitive_id = int(builder.latest['primitive_id'][selected])
        if primitive_id in by_id:
            primitive = by_id[primitive_id]
        else:
            # Preserve the old StopIteration and preceding partial vote updates.
            primitive = next(v for v in builder.latest_primitives if v.primitive_id == primitive_id)
        weight = float(np.clip(
            observation.association_probability
            * max(0.10, observation.refinement_confidence), 0.0, 1.0
        ))
        primitive.track_votes[observation.track_id] = (
            primitive.track_votes.get(observation.track_id, 0.0) + weight
        )
    for primitive in builder.latest_primitives:
        total = sum(primitive.track_votes.values())
        primitive.association_confidence = (
            max(primitive.track_votes.values()) / total if total > 0.0 else 0.0
        )


@contextmanager
def applied(builder):
    if getattr(builder, '_track_vote_index_active', False):
        raise RuntimeError('Nested track-vote patch rejected')
    original = builder._attach_track_votes
    if method_hash(original) != METHOD_SHA256:
        raise RuntimeError('Frozen track-vote source differs')
    had_instance_attribute = '_attach_track_votes' in builder.__dict__
    old_attribute = builder.__dict__.get('_attach_track_votes')
    def optimized(self, observations):
        return attach(self, observations, original)
    builder._attach_track_votes = MethodType(optimized, builder)
    builder._track_vote_index_active = True
    try:
        yield
    finally:
        if had_instance_attribute:
            builder._attach_track_votes = old_attribute
        else:
            del builder._attach_track_votes
        del builder._track_vote_index_active
