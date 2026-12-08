"""Only loop-invariant statistics; no memoization, fingerprints or input sharing."""
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import numpy as np


def verify_sources(runtime, locks):
    for name, expected in locks.items():
        if hashlib.sha256((Path(runtime)/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Frozen source mismatch: {name}")


def build_features(oracle, candidates):
    count = len(candidates)
    descriptor = np.asarray([max(0, v.descriptor_distance) for v in candidates], np.float32)
    reprojection = np.asarray([v.reprojection_error if math.isfinite(v.reprojection_error)
        and v.reprojection_error >= 0 else 0.0 for v in candidates], np.float32)
    depth_valid = np.asarray([math.isfinite(v.depth_error) and v.depth_error >= 0
        for v in candidates], bool)
    depth = np.asarray([v.depth_error if valid else 0.0
        for v, valid in zip(candidates, depth_valid)], np.float32)
    depth_min = float(np.min(depth[depth_valid])) if np.any(depth_valid) else 0.0
    denominator = float(max(1, count-1))
    # Empty groups never evaluate minima in the original scalar loop.
    if count:
        descriptor_min = float(np.min(descriptor))
        reprojection_min = float(np.min(reprojection))
        depth_valid_count = float(np.sum(depth_valid))
        log_count = math.log1p(count)
    features = np.zeros((count, oracle.input_dimension), np.float32)
    for node, candidate in enumerate(candidates):
        radians = candidate.orientation * 0.017453292519943295
        features[node, :19] = (
            descriptor[node], (descriptor[node]/100.0)**2,
            math.log1p(reprojection[node]), (min(reprojection[node], 50.0)/10.0)**2,
            math.log1p(depth[node]), min(depth[node], 2.0)**2,
            0.0 if depth_valid[node] else 1.0, float(candidate.scale_level),
            math.sin(radians), math.cos(radians),
            math.log1p(max(0, candidate.track_length)),
            math.log1p(max(0, candidate.keyframe_count)), log_count,
            descriptor[node]-descriptor_min, reprojection[node]-reprojection_min,
            depth[node]-depth_min if depth_valid[node] else 0.0,
            float(np.sum(descriptor < descriptor[node]))/denominator,
            float(np.sum(reprojection < reprojection[node]))/denominator,
            (float(np.sum(depth_valid & (depth < depth[node]))) if depth_valid[node]
             else depth_valid_count)/denominator)
        source = candidate.source if candidate.source in oracle.source_names else "unknown"
        features[node, 19+oracle.source_names.index(source)] = 1.0
    return ((features-oracle._vector("input_mean"))/oracle._vector("input_std")).astype(np.float32)


@contextmanager
def applied(adapter):
    """Patch this instance only; restore its original instance/class lookup."""
    present = "_build_features" in adapter.__dict__
    original = adapter.__dict__.get("_build_features")
    authoritative = adapter._build_features
    oracle = adapter._feature_oracle
    def dispatch(candidates):
        if len(candidates) < 2:
            return authoritative(candidates)
        return build_features(oracle, candidates)
    adapter._build_features = dispatch
    try:
        yield
    finally:
        if present:
            adapter._build_features = original
        else:
            del adapter._build_features
