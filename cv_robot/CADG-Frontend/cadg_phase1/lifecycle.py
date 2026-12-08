from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .types import LifecycleState, VisibilityState


@dataclass
class SlidingSupport:
    """Distinct observation times retained in a duration-based window."""

    duration_seconds: float
    timestamps: deque[float] = field(default_factory=deque)

    def add(self, timestamp: float) -> None:
        timestamp = float(timestamp)
        if not self.timestamps or timestamp > self.timestamps[-1] + 1e-9:
            self.timestamps.append(timestamp)
        self.prune(timestamp)

    def prune(self, timestamp: float) -> None:
        boundary = float(timestamp) - max(1e-3, self.duration_seconds)
        while self.timestamps and self.timestamps[0] < boundary:
            self.timestamps.popleft()

    def count(self, timestamp: float) -> int:
        self.prune(timestamp)
        return len(self.timestamps)


def observed_state(
    previous: LifecycleState,
    window_support: int,
    confirmation_minimum: int,
) -> LifecycleState:
    if previous == LifecycleState.REMOVED:
        return LifecycleState.CANDIDATE
    if previous in (LifecycleState.CONFIRMED, LifecycleState.STALE):
        return LifecycleState.CONFIRMED
    if window_support >= max(1, confirmation_minimum):
        return LifecycleState.CONFIRMED
    return LifecycleState.CANDIDATE


def missed_state(
    previous: LifecycleState,
    visibility: VisibilityState,
    seconds_since_seen: float,
    candidate_timeout_seconds: float,
    stale_after_seconds: float,
    remove_after_seconds: float,
    target_locked: bool,
) -> LifecycleState:
    """Apply conservative lifecycle transitions for one missed belief."""
    if previous == LifecycleState.REMOVED:
        return previous
    if previous == LifecycleState.CANDIDATE:
        return (
            LifecycleState.REMOVED
            if seconds_since_seen >= candidate_timeout_seconds
            else previous
        )
    if visibility in (VisibilityState.OCCLUDED, VisibilityState.OUT_OF_VIEW):
        return previous
    if seconds_since_seen >= stale_after_seconds:
        if seconds_since_seen >= remove_after_seconds and not target_locked:
            return LifecycleState.REMOVED
        return LifecycleState.STALE
    return previous
