# CADG Frontend

**Object-centric dynamic perception from RGB-D sequences**  
**基于双头 GAT 与种子驱动几何生长的动态场景感知前端**

### What this project does

CADG Frontend is a research prototype that maintains local surface geometry,
estimated object identity and motion evidence over an RGB-D sequence. It combines
a **dual-head graph attention network** with **seed-driven, constrained surface
growing**. The output is a *Probabilistic Object-Centric Dynamic Primitive* (PODP)
representation for downstream robot perception.

This release stops at perception. It is **not a complete autonomous grasping
system**, a VLA, or a real-time deployment claim. The supplied overall diagram
shows the broader intended architecture; **grasp decision and execution remain
future work**. The illustrated robot sequence is not evidence of an implemented
closed-loop grasping experiment.

![Overall concept; grasp decision and execution are future work](docs/images/system-concept.png)

### Design

```text
Aligned RGB-D + camera intrinsics + known T_world_camera
    → ORB observations, temporal tracks and association candidates
    → dual-head GAT: association confidence + instantaneous motion probability
    → reliable seeds + projected history + geometric bootstrap seeds
    → geometry / appearance / motion-constrained surface growing
    → local primitives, estimated object IDs and temporal motion states
    → analytical prediction, reprojection and observation-based correction
```

- **Association head:** encodes 24-D candidate features, applies two residual
  four-head GAT blocks, and predicts a bounded logit correction to a matching prior.
  Calibrated association scores support correspondence and seed reliability.
- **Motion head:** combines association-weighted context, observation features,
  slow temporal evidence and a fast transition-recovery branch. It predicts
  **current motion**, not a permanent static/dynamic object category. Object IDs
  are maintained by the downstream belief manager.
- **Surface growing:** uses local depth, 3-D distance, color, normal and motion
  consistency. Bounded geodesic growth partitions sampled surfaces into local
  primitives. Seeds are not restricted to high-motion points; projected tracks
  and bootstrap seeds support coverage where learned matches are sparse.
- **Temporal maintenance:** connects track evidence to primitives, manages
  candidate/confirmed/stale states, and exports object-level motion evidence and
  analytical state estimates. This is a perception-state loop, not a robot-control loop.
- **Engineering:** retains the accepted optimization baseline B: reused geometric
  adjacency, loop-invariant feature statistics, explicit shared GAT inputs, batched
  group reductions, component indexing and indexed track-vote attachment.
  The experimental 90%-coverage early-stop modification is **not enabled**.

<details>
<summary>Dual-head GAT architecture</summary>

![Dual-head GAT](docs/images/dual-head-gat.png)

The graph is built over association candidates for an observation, not directly
over complete objects. Temporal branches consume derived geometric/track features,
not raw video tensors. Motion probabilities and association probabilities have
different meanings; neither alone establishes grasp suitability.

</details>

### Completion and evidence

| Component | Status in this release |
|---|---|
| RGB-D sequence loading, ORB tracking, trained GAT inference | Implemented; frozen checkpoints included |
| Seeded geometry, cross-frame primitive/object bookkeeping | Implemented |
| Motion evidence and analytical state update | Implemented |
| Offline simulation-sequence verification and timing experiments | Historical engineering evidence; see table below |
| Real-robot grasp policy, collision-aware planning, execution | Not included / not established by this release |
| Training from scratch and complete raw dataset | Not included; this is an inference/frontend release |

The final track-vote optimization was accepted on **scene_004 and scene_009**:
61 frames per scene, four baseline/optimized pairs per scene, **16 runs / 976
processed frames**. These are repetitions of two sequences, not 976 independent
test scenes. Historical environment: RTX 4090, Python 3.10.21, PyTorch 2.2.0+cu121,
NumPy 1.26.4, OpenCV 4.10.0, CPU thread limits set to one.

| Mean time per frame | Before track-vote indexing | Accepted baseline B | Reduction |
|---|---:|---:|---:|
| Full frame wall time | 1638.91 ms | 1548.36 ms | 5.53% |
| PODP integration | 645.85 ms | 568.15 ms | 12.03% |
| Track-vote attachment | 135.57 ms | 62.41 ms | 53.97% |

These rows are **nested**, not additive. This table isolates the final indexing
change on top of earlier accepted optimizations; it is not the cumulative speedup
from the original system. Tested outputs passed the experiment's equivalence
checks. General exactness across all inputs and guaranteed tail-latency improvement
were **not proven**. The automatic timing verdict retained a review flag; the
subsequent engineering acceptance selected this baseline. No new server benchmark
or accuracy claim is implied by repackaging. Source: [accepted summary](docs/benchmark_summary.json).

The displayed outputs show local surface partitions, estimated IDs and motion
scores. They do not establish perfect instance segmentation, complete object
reconstruction or grasp success. Raw masks and motion ground truth are not required
by the inference entry point.

Unlike frame-wise motion detection that primarily indicates where motion occurs, this system maintains an object-centric representation of **what is observed, how its local geometry is organized, and how its motion state evolves over time**. The association head supports reliable cross-frame correspondence, while the motion head combines fast and slow temporal evidence to address both sustained motion and changes such as stopping or restarting. Seed-driven surface growing connects sparse, reliable observations to bounded geometric regions, producing local primitives with estimated identities, motion probabilities, and confidence. This design separates object persistence from instantaneous motion: an object can remain represented while temporarily stationary or briefly unobserved. With known camera poses, geometric reasoning also helps distinguish viewpoint changes from object motion. Compared with motion masks or isolated point predictions, the resulting representation provides a more structured interface for downstream tracking, scene understanding, and robotic interaction. These are the intended functional advantages of the architecture; broader superiority in accuracy, robustness, or computational efficiency still requires systematic comparative evaluation.

### Quick start

Use a dedicated **Python 3.10** environment. For the historical CUDA stack:

```bash
python -m pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python scripts/verify_release.py
python -B -m unittest discover -s tests -v
```

For a CPU-only environment, install the corresponding CPU PyTorch build instead.
No PyTorch Geometric, custom CUDA compilation, simulator or robot SDK is needed
for this inference package. Run commands from the repository root.

Generate a deterministic **toy input** and exercise the full frontend:

```bash
python scripts/make_synthetic_demo.py --output data/toy
python -B run_frontend.py --manifest data/toy/manifest.csv --config data/toy/config.json --output outputs/toy --device cpu
python scripts/render_output.py --manifest data/toy/manifest.csv --output outputs/toy --destination outputs/toy_figures
```

This smoke test uses synthetic textured planes; it is **not** a realistic scene or
an accuracy benchmark. For your own data:

```bash
python -B run_frontend.py --manifest /path/to/sequence/manifest.csv --config configs/tabletop.json --output outputs/my_sequence --device cuda
```

**First adapt camera calibration, depth scale and world-coordinate workspace bounds**
in the config. The supplied bounds belong to the original tabletop setup.
`--device cuda` uses the accepted pinned-I/O executor; `--reference` selects its
reference implementation. CPU mode is for functional testing, not reproduction
of the RTX 4090 timing result. Nonempty output directories are preserved.

Input CSV (paths relative to the manifest, timestamps in seconds):

```csv
frame_id,timestamp,rgb_path,depth_path,pose_path
0,0.0,rgb/000000.png,depth/000000.png,pose/000000.txt
1,0.066666667,rgb/000001.png,depth/000001.png,pose/000001.txt
```

RGB and depth must be registered and have equal dimensions. Recommended input:
640×480 color images and uint16 depth PNGs; metric depth equals stored depth divided
by `depth_scale`. Each pose file contains 16 row-major values for **T_world_camera**
(camera → world, translation in metres). Supply time-ordered, uniquely numbered
frames with reliable camera poses; this project does not estimate camera poses
from scratch. Other resolutions require scrutiny because some learned observation
features use 640×480 normalization.

Outputs include `run_summary.json`, `frame_probabilities.csv`, per-frame
`podp_labels/*.npz`, primitive/object histories and colored `.ply` point clouds.
The rendering script colors sampled geometry only; it does not fill missing
pixels to imply full instance masks.

Packaging validation: 11 local regression tests and a six-frame CPU run with the
bundled checkpoints. The repackaged frontend matched the original accepted
overlay on all 16 CSV/PLY/NPZ result files (NPZ arrays compared byte-for-byte;
timing and path metadata excluded). This is a synthetic equivalence check, not
a new real-scene or CUDA benchmark. See [release validation](docs/release_validation.json)
for the local software versions, which differ from the historical server stack.

### Repository

```text
cadg_phase1/        Frozen perception runtime and accepted optimizations
models/            Association checkpoint, motion checkpoint, legacy feature/prior weights
configs/           Portable tabletop example
scripts/           Integrity check, toy input and output visualization
tests/             Synthetic regression and pretrained runtime checks
docs/              Architecture figures, compact evidence and provenance
run_frontend.py    Inference entry point
```

Run one pipeline per process: an accepted component-index optimization temporarily
replaces a class method and is not intended for concurrent threads. Core source and
model bytes retain their original integrity locks. See [provenance](docs/provenance.json)
and [distribution notice](NOTICE.md). No open-source license has been selected yet.
