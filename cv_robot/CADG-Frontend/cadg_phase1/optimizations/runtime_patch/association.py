# Mechanically derived from SHA-locked source; see PATCH.diff.
def compute_shared(self, candidates, *, frame_token):
    if not candidates:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty.copy(), FrameInputs.empty(self, frame_token)
    grouped: dict[int, list[int]] = defaultdict(list)
    for index, candidate in enumerate(candidates):
        grouped[int(candidate.feature_id)].append(index)
    group_indices = list(grouped.values())
    maximum_candidates = max(len(indices) for indices in group_indices)
    if maximum_candidates > 5:
        raise RuntimeError(
            f"Checkpoint supports at most 5 candidates, got {maximum_candidates}"
        )
    count = len(group_indices)
    edge = np.zeros((count, 5, self.input_dimension), dtype=np.float32)
    valid = np.zeros((count, 5), dtype=bool)
    baseline = np.full((count, 5), 0.5, dtype=np.float32)
    for row, indices in enumerate(group_indices):
        group_candidates = [candidates[original] for original in indices]
        group_features = self._build_features(group_candidates)
        for column, original in enumerate(indices):
            candidate = candidates[original]
            edge[row, column] = group_features[column]
            baseline[row, column] = self._baseline(candidate)
            valid[row, column] = True
    shared = FrameInputs.create(self, frame_token, candidates, grouped, edge, valid, baseline)
    result = np.zeros(len(candidates), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, count, self.batch_size):
            stop = min(start + self.batch_size, count)
            edge_tensor = torch.from_numpy(edge[start:stop]).to(self.device)
            valid_tensor = torch.from_numpy(valid[start:stop]).to(self.device)
            baseline_tensor = torch.from_numpy(baseline[start:stop]).to(self.device)
            logits, _ = self.model._association_forward(
                edge_tensor, valid_tensor, baseline_tensor
            )
            probabilities = torch.sigmoid(
                logits / self.model.association_temperature
                + self.model.association_calibration_bias
            ).cpu().numpy()
            for local_row, indices in enumerate(group_indices[start:stop]):
                for column, original in enumerate(indices):
                    result[original] = probabilities[local_row, column]
    # Dynamic output is deliberately unavailable: this stage replays only the
    # association path and must not silently train or deploy the dynamic head.
    return result, np.zeros_like(result), shared
