from __future__ import annotations

import csv
import json
import time
from dataclasses import fields
from pathlib import Path

from .analytic_dual_loop import AnalyticDualLoop, AnalyticDualLoopConfig
from .dynamic_head_v3_runtime import DynamicHeadV3Runtime
from .gat import FrozenDualHeadGAT
from .gat_dynamic_v2.adapted_association import AdaptedAssociationOracle
from .io import FrameManifest
from .motion_evidence import ObjectMotionEvidence, ObjectMotionEvidenceConfig
from .object_belief import ObjectBeliefConfig, ObjectBeliefManager
from .podp import PODPBuilder, PODPConfig
from .point_map import PointCloudMap, PointMapConfig
from .semantic_motion import ObjectSemanticMotion, SemanticMotionConfig
from .tracker import TemporalGatTracker
from .types import CameraIntrinsics, FrameResult
from .uprm import Evidence, UPRM, UPRMConfig


def _dataclass_from_dict(cls, values: dict):
    names = {field.name for field in fields(cls)}
    unexpected = sorted(set(values) - names)
    if unexpected:
        raise RuntimeError(f"Unexpected {cls.__name__} keys: {unexpected}")
    return cls(**values)


def _current_motion_risk(observation, dynamic_v2_enabled: bool) -> float | None:
    """Return current-motion risk without consulting legacy identity output."""
    if dynamic_v2_enabled and observation.gat_dynamic_probability >= 0.0:
        return float(observation.gat_dynamic_probability)
    return None


class CadgPythonPipeline:
    def __init__(
        self, config_path: str | Path, output_directory: str | Path,
        disable_uprm: bool = False, disable_podp: bool = False,
        target_object_id: int | None = None,
        disable_point_map: bool = False,
    ):
        self.config_path = Path(config_path).resolve()
        self.output = Path(output_directory).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.camera = _dataclass_from_dict(CameraIntrinsics, self.config["camera"])
        gat_config = self.config["gat"]
        association_v3_config = self.config.get("association_v3", {})
        if bool(association_v3_config.get("enabled", False)):
            self.gat = AdaptedAssociationOracle(
                gat_config["weights"], association_v3_config["checkpoint"],
                expected_checkpoint_sha256=association_v3_config.get(
                    "expected_checkpoint_sha256"
                ),
                device=association_v3_config.get("device"),
            )
            configured_gate = float(gat_config.get("association_gate", 0.93))
            if abs(configured_gate - self.gat.selected_gate) > 1e-12:
                raise RuntimeError(
                    "Configured association gate differs from the frozen adapter"
                )
        else:
            self.gat = FrozenDualHeadGAT(
                gat_config["weights"],
                strict_hash=bool(gat_config.get("strict_hash", True)),
            )
        dynamic_v2_config = self.config.get("dynamic_head_v2", {})
        dynamic_v3_config = self.config.get("dynamic_head_v3", {})
        if bool(dynamic_v2_config.get("enabled", False)) and bool(
            dynamic_v3_config.get("enabled", False)
        ):
            raise RuntimeError("Dynamic head v2 and v3 cannot be enabled together")
        self.dynamic_head_v2 = None
        self.dynamic_head_v3 = None
        if bool(dynamic_v3_config.get("enabled", False)):
            if not bool(association_v3_config.get("enabled", False)):
                raise RuntimeError("Dynamic head v3 requires association_v3")
            self.dynamic_head_v3 = DynamicHeadV3Runtime(
                dynamic_v3_config["checkpoint"], self.gat,
                execution_mode=dynamic_v3_config.get(
                    "execution_mode", "reference"
                ),
                device=dynamic_v3_config.get("device", "auto"),
                strict_hash=bool(dynamic_v3_config.get("strict_hash", True)),
            )
            self.dynamic_head_v2 = self.dynamic_head_v3
        elif bool(dynamic_v2_config.get("enabled", False)):
            raise RuntimeError(
                "This isolated format-v7 candidate does not enable the legacy v2 head"
            )
        self.tracker = TemporalGatTracker(
            self.camera, self.gat,
            association_gate=gat_config.get("association_gate", 0.22),
            maximum_candidates=gat_config.get("maximum_candidates", 5),
            orb_features=gat_config.get("orb_features", 1200),
            dynamic_head_v2=self.dynamic_head_v2,
        )
        self.uprm_enabled = bool(self.config.get("uprm_enabled", True)) and not disable_uprm
        self.podp_enabled = bool(self.config.get("podp_enabled", True)) and not disable_podp
        self.point_map_enabled = bool(
            self.config.get("point_map_enabled", True)
        ) and not disable_point_map
        self.uprm = UPRM(_dataclass_from_dict(UPRMConfig, self.config.get("uprm", {})))
        map_config = _dataclass_from_dict(PointMapConfig, self.config.get("map", {}))
        self.point_map = (
            PointCloudMap(self.camera, map_config)
            if self.point_map_enabled else None
        )
        podp_config = _dataclass_from_dict(PODPConfig, self.config["podp"])
        podp_config.enabled = self.podp_enabled
        self.podp = PODPBuilder(self.camera, podp_config)
        belief_config = _dataclass_from_dict(
            ObjectBeliefConfig, self.config.get("object_belief", {})
        )
        belief_config.enabled = belief_config.enabled and self.podp_enabled
        self.object_belief = ObjectBeliefManager(belief_config)
        motion_config = _dataclass_from_dict(
            ObjectMotionEvidenceConfig, self.config.get("motion_evidence", {})
        )
        motion_config.enabled = motion_config.enabled and self.podp_enabled
        self.motion_evidence = ObjectMotionEvidence(motion_config)
        semantic_config = _dataclass_from_dict(
            SemanticMotionConfig, self.config.get("semantic_motion", {})
        )
        semantic_config.validate()
        self.semantic_motion = (
            ObjectSemanticMotion(semantic_config)
            if self.dynamic_head_v2 is not None and self.podp_enabled else None
        )
        dual_config = _dataclass_from_dict(
            AnalyticDualLoopConfig, self.config.get("analytic_dual_loop", {})
        )
        dual_config.enabled = dual_config.enabled and self.podp_enabled
        self.dual_loop = AnalyticDualLoop(self.camera, dual_config)
        self.requested_target_object_id = target_object_id

    def run(self, manifest_path: str | Path) -> dict:
        manifest = FrameManifest(manifest_path)
        probability_path = self.output / "frame_probabilities.csv"
        started = time.perf_counter()
        frame_summaries = []
        valid_gat_outputs = 0
        seed_counts: list[int] = []
        seed_kind_totals: dict[str, int] = {}
        timings = {"load": 0.0, "tracker_gat": 0.0, "uprm_log": 0.0,
                   "point_map": 0.0, "podp": 0.0,
                   "analytic_dual_loop": 0.0,
                   "motion_evidence": 0.0, "semantic_motion": 0.0,
                   "export": 0.0}
        tracker_timings = {
            "orb": 0.0, "candidate_build": 0.0,
            "gat": 0.0, "assignment_export": 0.0,
        }
        with probability_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow((
                "frame_id", "timestamp", "feature_id", "track_id",
                "association_probability", "gat_dynamic_probability",
                "dynamic_identity_probability", "motion_probability",
                "uprm_dynamic_probability", "uprm_confidence",
                "u", "v", "world_x", "world_y", "world_z",
            ))
            for index in range(len(manifest.records)):
                stage = time.perf_counter()
                frame = manifest.load(index)
                timings["load"] += time.perf_counter() - stage
                stage = time.perf_counter()
                observations = self.tracker.process(frame)
                timings["tracker_gat"] += time.perf_counter() - stage
                for key, value in self.tracker.last_timing.items():
                    tracker_timings[key] += value
                stage = time.perf_counter()
                for observation in observations:
                    if observation.gat_dynamic_probability >= 0.0:
                        valid_gat_outputs += 1
                    v2_motion_risk = _current_motion_risk(
                        observation, self.dynamic_head_v2 is not None
                    )
                    if v2_motion_risk is not None:
                        # C1 defines this map channel as current motion risk. The
                        # checkpoint's historical identity output is ignored.
                        observation.refined_dynamic_probability = v2_motion_risk
                        observation.refinement_confidence = observation.association_probability
                    elif self.uprm_enabled:
                        estimate = self.uprm.update(Evidence(
                            track_id=observation.track_id, timestamp=frame.timestamp,
                            association_probability=observation.association_probability,
                            gat_dynamic_probability=observation.gat_dynamic_probability,
                            motion_probability=observation.motion_probability,
                            neighborhood_risk_probability=0.5,
                        ))
                        observation.refined_dynamic_probability = estimate.dynamic_probability
                        observation.refinement_confidence = estimate.confidence
                    else:
                        observation.refined_dynamic_probability = (
                            observation.gat_dynamic_probability
                            if observation.gat_dynamic_probability >= 0.0
                            else observation.motion_probability
                        )
                        observation.refinement_confidence = observation.association_probability
                    writer.writerow((
                        frame.frame_id, frame.timestamp, observation.feature_id,
                        observation.track_id, observation.association_probability,
                        observation.gat_dynamic_probability,
                        observation.dynamic_identity_probability,
                        observation.motion_probability,
                        observation.refined_dynamic_probability,
                        observation.refinement_confidence, *observation.pixel,
                        *observation.world_point,
                    ))
                timings["uprm_log"] += time.perf_counter() - stage
                stage = time.perf_counter()
                static_count, dynamic_count = (0, 0)
                if self.point_map is not None:
                    static_count, dynamic_count = self.point_map.integrate(
                        frame, observations
                    )
                timings["point_map"] += time.perf_counter() - stage
                stage = time.perf_counter()
                dual_prediction = self.dual_loop.predict(
                    frame,
                    self.object_belief.primitive_beliefs,
                    self.object_belief.object_beliefs,
                ) if self.podp_enabled else None
                timings["analytic_dual_loop"] += time.perf_counter() - stage
                stage = time.perf_counter()
                primitive_count = self.podp.integrate(frame, observations) if self.podp_enabled else 0
                if self.podp_enabled:
                    seed_counts.append(self.podp.latest_seed_count)
                    for kind, count in self.podp.latest_seed_kind_counts.items():
                        seed_kind_totals[kind] = seed_kind_totals.get(kind, 0) + count
                    assignments = self.object_belief.update(
                        frame, self.podp.latest_primitives,
                        (
                            self.camera.fx, self.camera.fy,
                            self.camera.cx, self.camera.cy,
                            self.camera.depth_scale,
                        ),
                    )
                    if (
                        self.requested_target_object_id is not None
                        and self.object_belief.target_object_id is None
                        and self.requested_target_object_id
                        in self.object_belief.object_beliefs
                    ):
                        self.object_belief.lock_target(self.requested_target_object_id)
                    self.podp.assign_object_ids(assignments)
                timings["podp"] += time.perf_counter() - stage
                stage = time.perf_counter()
                dual_estimates = {}
                if self.podp_enabled and dual_prediction is not None:
                    dual_estimates = self.dual_loop.correct(
                        frame, self.podp.latest_primitives, dual_prediction,
                        self.object_belief.object_beliefs,
                    )
                timings["analytic_dual_loop"] += time.perf_counter() - stage
                stage = time.perf_counter()
                motion_estimates = {}
                if self.podp_enabled:
                    active_object_ids = {
                        int(object_id)
                        for object_id, value in self.object_belief.object_beliefs.items()
                        if value.primitive_ids
                    }
                    visible_object_ids = {
                        int(object_id)
                        for object_id, value in self.object_belief.object_beliefs.items()
                        if value.visibility_state.value == "visible"
                    }
                    motion_estimates = self.motion_evidence.update(
                        frame.frame_id, frame.timestamp, observations,
                        self.object_belief.track_objects,
                        active_object_ids, visible_object_ids,
                    )
                    self.object_belief.apply_motion_evidence(
                        frame.frame_id, motion_estimates
                    )
                    self.podp.apply_object_motion(motion_estimates)
                timings["motion_evidence"] += time.perf_counter() - stage
                stage = time.perf_counter()
                semantic_estimates = {}
                if self.semantic_motion is not None:
                    semantic_estimates = self.semantic_motion.update(
                        frame.frame_id, observations,
                        self.object_belief.track_objects,
                        self.object_belief.object_beliefs,
                    )
                    self.object_belief.apply_semantic_motion(
                        frame.frame_id, semantic_estimates
                    )
                    self.podp.apply_object_motion(semantic_estimates)
                if self.podp_enabled and self.object_belief.config.export_frame_labels:
                    self.podp.export_frame_labels(self.output, frame.frame_id)
                timings["semantic_motion"] += time.perf_counter() - stage
                belief_summary = self.object_belief.summary()
                result = FrameResult(
                    frame_id=frame.frame_id, timestamp=frame.timestamp,
                    observations=observations, static_points_integrated=static_count,
                    dynamic_points_observed=dynamic_count,
                    podp_primitives_observed=primitive_count,
                    podp_points_observed=len(self.podp.latest["position"]),
                    object_beliefs_active=belief_summary["active_objects"],
                    object_beliefs_visible=belief_summary["visible_objects"],
                )
                summary = {
                    "frame": result.frame_id, "observations": len(result.observations),
                    "static": result.static_points_integrated,
                    "dynamic": result.dynamic_points_observed,
                    "podp_primitives": result.podp_primitives_observed,
                    "podp_points": result.podp_points_observed,
                    "podp_initial_components": self.podp.latest_initial_component_count,
                    "podp_surface_deduplications": self.podp.latest_merge_count,
                    "podp_seeds": self.podp.latest_seed_count,
                    "podp_seed_kinds": dict(self.podp.latest_seed_kind_counts),
                    "object_beliefs": result.object_beliefs_active,
                    "visible_objects": result.object_beliefs_visible,
                    "candidate_primitives": belief_summary["candidate_primitives"],
                    "confirmed_primitives": belief_summary["confirmed_primitives"],
                    "stale_primitives": belief_summary["stale_primitives"],
                    "dynamic_objects": belief_summary["dynamic_objects"],
                    "motion_objects": sum(
                        value.evidence_available
                        for value in motion_estimates.values()
                    ),
                    "semantic_motion_objects": len(semantic_estimates),
                    "dual_loop_objects": len(dual_estimates),
                    "dual_loop_evidence_objects": sum(
                        value.evidence_available
                        for value in dual_estimates.values()
                    ),
                }
                frame_summaries.append(summary)
                print(" ".join(f"{key}={value}" for key, value in summary.items()), flush=True)
        stage = time.perf_counter()
        if self.point_map is not None:
            self.point_map.export(self.output)
        if self.podp_enabled:
            self.podp.export(self.output)
            self.object_belief.export(self.output)
            self.motion_evidence.export(self.output)
            if self.semantic_motion is not None:
                self.semantic_motion.export(self.output)
            self.dual_loop.export(self.output)
        timings["export"] += time.perf_counter() - stage
        if len(manifest.records) > 1 and valid_gat_outputs == 0:
            raise RuntimeError("No valid frozen-GAT dynamic outputs were produced")
        if self.podp_enabled and not self.podp.history:
            raise RuntimeError("PODP produced no primitives in the configured workspace")
        report = {
            "status": "PASS",
            "implementation": "python",
            "config": str(self.config_path),
            "manifest": str(Path(manifest_path).resolve()),
            "output": str(self.output),
            "frames": len(manifest.records),
            "elapsed_seconds": time.perf_counter() - started,
            "stage_seconds": timings,
            "mean_stage_seconds_per_frame": {
                key: value / len(manifest.records) for key, value in timings.items()
            },
            "tracker_breakdown_seconds": tracker_timings,
            "mean_tracker_breakdown_seconds_per_frame": {
                key: value / len(manifest.records)
                for key, value in tracker_timings.items()
            },
            "uprm_enabled": self.uprm_enabled,
            "podp_enabled": self.podp_enabled,
            "experiment_mode": self.config.get("experiment_mode", "unspecified"),
            "point_map_enabled": self.point_map_enabled,
            "analytic_dual_loop_enabled": self.dual_loop.config.enabled,
            "analytic_state_isolated": True,
            "valid_gat_dynamic_outputs": valid_gat_outputs,
            "podp_history_rows": len(self.podp.history),
            "podp_segmentation_mode": self.podp.config.segmentation_mode,
            "seeded_primitives": {
                "total_seeds": sum(seed_counts),
                "mean_seeds_per_frame": (
                    sum(seed_counts) / len(seed_counts) if seed_counts else 0.0
                ),
                "seed_kind_counts": seed_kind_totals,
            },
            "object_belief": self.object_belief.summary(),
            "motion_evidence": self.motion_evidence.report(),
            "dynamic_head_v2": (
                self.dynamic_head_v2.report()
                if self.dynamic_head_v2 is not None and self.dynamic_head_v3 is None
                else {"enabled": False}
            ),
            "dynamic_head_v3": (
                self.dynamic_head_v3.report()
                if self.dynamic_head_v3 is not None
                else {"enabled": False}
            ),
            "semantic_motion": (
                self.semantic_motion.report() if self.semantic_motion is not None
                else {"enabled": False}
            ),
            "analytic_dual_loop": self.dual_loop.report(),
            "gat": self.gat.report(),
            "last_frame": frame_summaries[-1],
        }
        (self.output / "run_summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report
