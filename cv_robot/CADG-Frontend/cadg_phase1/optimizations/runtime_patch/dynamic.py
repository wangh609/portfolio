# Mechanically derived from SHA-locked source; see PATCH.diff.
def infer(
    self,
    candidate_groups: Sequence[Sequence[Candidate]],
    observations: Sequence[TemporalObservation],
    histories: Sequence[Sequence[TemporalObservation]],
    *, shared_inputs=None, frame_token=None, group_ids=None,
) -> DynamicHeadV3Result:
    started = time.perf_counter()
    if not (len(candidate_groups) == len(observations) == len(histories)):
        raise ValueError("Dynamic-head-v3 batch inputs have inconsistent lengths")
    batch = len(candidate_groups)
    if batch == 0 and shared_inputs is not None:
        shared_inputs.select(self.feature_oracle, frame_token, group_ids, candidate_groups)
    if batch == 0:
        empty = np.empty(0, np.float32)
        return DynamicHeadV3Result(empty, empty, empty, np.empty((0, 3), np.float32))
    feature_started = time.perf_counter()
    if shared_inputs is None:
        edge = np.zeros((batch, MAXIMUM_CANDIDATES, 24), np.float32)
        valid = np.zeros((batch, MAXIMUM_CANDIDATES), bool)
        baseline = np.full((batch, MAXIMUM_CANDIDATES), 0.5, np.float32)
    else:
        edge, valid, baseline = shared_inputs.select(
            self.feature_oracle, frame_token, group_ids, candidate_groups)
    node = np.empty((batch, 5), np.float32)
    temporal = np.empty((batch, 12), np.float32)
    fast = np.empty((batch, 12), np.float32)
    world_velocity = np.empty((batch, 3), np.float32)
    for row, (group_value, observation, history) in enumerate(
        zip(candidate_groups, observations, histories)
    ):
        group = list(group_value)
        count = len(group)
        if not 1 <= count <= MAXIMUM_CANDIDATES:
            raise ValueError(f"Invalid candidate count: {count}")
        if shared_inputs is None:
            edge[row, :count] = self.feature_oracle._build_features(group)
            valid[row, :count] = True
            baseline[row, :count] = [
                self.feature_oracle._baseline(value) for value in group
            ]
        node[row] = self._node_features(observation, count)
        slow = _dynamic_module.build_temporal_features(observation, history)
        rapid = _dynamic_module.build_fast_temporal_features(observation, history, slow)
        slow[1:8] = np.clip(slow[1:8], -2.0, 2.0)
        rapid[1:8] = np.clip(rapid[1:8], -2.0, 2.0)
        rapid[10] = np.clip(rapid[10], 0.0, 4.0)
        temporal[row] = slow
        fast[row] = rapid
        world_velocity[row] = slow[4:7]
    feature_seconds = time.perf_counter() - feature_started
    arrays = {
        "edge_features": edge,
        "valid_edges": valid,
        "baseline": baseline,
        "node_features": node,
        "temporal_features": temporal,
        "fast_temporal_features": fast,
    }
    if self.execution_mode == "reference":
        motion, transition, timing = self._execute_reference(arrays)
    else:
        motion, transition, timing = self._execute_pinned(arrays)
    total_seconds = time.perf_counter() - started
    self.last_timing = {
        "feature_build_seconds": feature_seconds,
        **timing,
        "total_seconds": total_seconds,
        "samples": batch,
    }
    self.timing_totals["calls"] += 1
    self.timing_totals["samples"] += batch
    for name in (
        "feature_build_seconds", "cpu_stage_seconds",
        "host_to_device_seconds", "model_seconds",
        "postprocess_seconds", "total_seconds",
    ):
        self.timing_totals[name] += float(self.last_timing[name])
    identity = np.full(batch, -1.0, np.float32)
    return DynamicHeadV3Result(
        np.asarray(motion, np.float32), identity,
        np.asarray(transition, np.float32), world_velocity,
    )
