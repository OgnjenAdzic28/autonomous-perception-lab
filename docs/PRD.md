# Autonomous Perception Lab PRD

## 1. Summary

Autonomous Perception Lab is a research-style computer vision and systems project
that turns public autonomous driving datasets into an end-to-end perception stack:
object detection, monocular depth, multi-object tracking, simple 3D/bird's-eye
projection, quantitative evaluation, and a polished replay viewer.

The project is designed to replace weaker portfolio entries such as scraper or
game-stat projects with something that demonstrates real ML ability, systems
range, reproducibility, and visual taste.

The finished artifact should feel like a small research lab, not a tutorial:

- A reproducible Python ML pipeline.
- A Rust or Rust-adjacent replay/visualization component.
- Benchmarks, ablations, and failure analysis.
- A short paper-style report.
- A demo video that is strong enough to post on LinkedIn/X.

## 2. Product Goal

Build a portfolio-grade autonomous perception pipeline that can answer:

> Given a driving scene, what objects are present, how far away are they, how do
> they move over time, and what does that look like in a camera plus top-down
> view?

The end result should show:

1. Raw camera frames from a public dataset.
2. 2D detections for cars, pedestrians, cyclists, traffic cones, and other
   dataset-supported classes.
3. Monocular depth estimation or dataset-provided depth/LiDAR-assisted depth
   where available.
4. Multi-object tracking with persistent IDs.
5. A bird's-eye-view scene projection.
6. A replay viewer with synchronized overlays, tracks, depth, metrics, and
   exportable clips.

## 3. Non-Goals

- Do not try to beat state-of-the-art leaderboards.
- Do not train a huge foundation model from scratch.
- Do not require expensive cloud GPU for the minimum viable version.
- Do not build a generic dashboard with fake charts.
- Do not make unsupported safety claims such as "self-driving ready."
- Do not ship private or restricted dataset files in the repository.

## 4. Target Audience

Primary audience:

- Startup hiring managers.
- ML/CV internship reviewers.
- Technical founders.
- Engineers looking at the GitHub repo from the portfolio.

Secondary audience:

- LinkedIn/X viewers who need to understand the project from a short video.

The first impression should be: this person can connect ML research, engineering,
benchmarking, and product-quality presentation.

## 5. Success Criteria

The project is complete when all of the following are true:

- A new public GitHub repository exists with clean setup instructions.
- `nuScenes mini` runs end to end from download/prep to replay export.
- At least one KITTI split or sample sequence is supported as a secondary dataset
  adapter.
- The pipeline produces detections, depth, tracks, and BEV visualizations.
- The repo includes a paper-style report with methodology, metrics, ablations,
  and failure cases.
- A demo video under 90 seconds exists and can be embedded on the portfolio.
- The project has deterministic tests for data parsing, geometry, tracking, and
  metric computation.
- CI runs lint, type checks where applicable, Python tests, Rust tests, and a
  smoke pipeline on a tiny fixture.
- The README has exact commands that a reviewer can run without guessing.

## 6. Public Positioning

Portfolio title:

**Autonomous Perception Lab**

Short portfolio row:

**Autonomous Perception Lab - 2026**

Resume bullet option:

> Built an autonomous driving perception pipeline over nuScenes/KITTI with
> object detection, monocular depth, multi-object tracking, bird's-eye-view
> projection, Rust-backed replay visualization, and reproducible benchmark
> reports.

LinkedIn/X post angle:

> I built a mini autonomous driving perception lab: raw driving scenes in,
> synchronized camera/depth/tracking/BEV replay out. Python for the ML pipeline,
> Rust for the replay layer, and a paper-style benchmark report.

## 7. Dataset Strategy

### 7.1 Primary Dataset: nuScenes Mini

Use `nuScenes mini` first because it is small enough for local iteration while
still having real autonomous driving sensor context and an official devkit.

Official references:

- nuScenes site and dataset: https://www.nuscenes.org/nuscenes
- nuScenes devkit: https://github.com/nutonomy/nuscenes-devkit
- nuScenes tutorial: https://www.nuscenes.org/tutorials/nuscenes_tutorial.html

Expected local path:

```bash
data/raw/nuscenes/
```

The project should support the tutorial's common layout where the dataset is
available under a root directory and the devkit loads the `v1.0-mini` metadata.

### 7.2 Secondary Dataset: KITTI

Use KITTI after the nuScenes path is stable. KITTI is useful for object
detection, tracking, calibration, and classic autonomous driving evaluation.

Official references:

- KITTI Vision Benchmark Suite: https://www.cvlibs.net/datasets/kitti/
- KITTI 3D object detection benchmark: https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d
- KITTI tracking benchmark: https://www.cvlibs.net/datasets/kitti/eval_tracking.php
- AWS Open Data registry mirror: https://registry.opendata.aws/kitti/

Expected local path:

```bash
data/raw/kitti/
```

KITTI support does not need to cover every benchmark at first. The v1 target is a
small detection/tracking adapter plus calibration parsing and replay export.

### 7.3 Dataset Rules

- Keep raw data out of Git.
- Store only tiny synthetic fixtures in `tests/fixtures`.
- Provide scripts that download or verify dataset presence.
- Document account/registration requirements when direct download requires user
  registration.
- Provide `DATASET_ROOT` and per-dataset environment variables.

## 8. Technical Architecture

### 8.1 Repository Layout

```text
autonomous-perception-lab/
  README.md
  pyproject.toml
  uv.lock
  Cargo.toml
  crates/
    replay_viewer/
    perception_core/
  python/
    apl/
      datasets/
        nuscenes_adapter.py
        kitti_adapter.py
      geometry/
        calibration.py
        projection.py
        bev.py
      models/
        detection.py
        depth.py
        export_onnx.py
      tracking/
        bytetrack_adapter.py
        simple_kalman.py
      evaluation/
        detection_metrics.py
        tracking_metrics.py
        depth_metrics.py
      visualization/
        overlays.py
        export_video.py
      pipeline/
        run_scene.py
        run_benchmark.py
  configs/
    nuscenes_mini.yaml
    kitti_smoke.yaml
  data/
    raw/
    processed/
    artifacts/
  reports/
    paper.md
    figures/
    metrics/
  notebooks/
    00_dataset_exploration.ipynb
    01_failure_analysis.ipynb
  tests/
    fixtures/
    test_geometry.py
    test_datasets.py
    test_tracking.py
    test_metrics.py
  scripts/
    setup_env.sh
    fetch_nuscenes_mini.sh
    verify_data.py
    run_smoke.sh
    export_demo.sh
  .github/
    workflows/
      ci.yml
```

### 8.2 Language Split

Python owns:

- Dataset adapters.
- Model inference.
- Training/fine-tuning experiments.
- Metrics and ablations.
- Report artifact generation.

Rust owns:

- Replay format reader.
- Optional high-performance overlay/replay viewer.
- Geometry primitives that benefit from strong typing.
- Benchmarkable inference wrapper if ONNX Runtime/Candle is added.

Recommended Rust options:

- `rerun` SDK for fast robotics/CV visualization.
- `wgpu` for a custom viewer if the project needs more visual control.
- `ort` or ONNX Runtime bindings for Rust inference experiments.

Official references:

- Rerun: https://rerun.io/docs/getting-started
- Rerun repository: https://github.com/rerun-io/rerun
- ONNX Runtime: https://onnxruntime.ai/docs/
- ONNX Runtime Rust docs: https://docs.rs/onnxruntime

### 8.3 Core Pipeline

Pipeline stages:

1. Load scene metadata and calibrated camera frames.
2. Run 2D detector on selected camera stream.
3. Run monocular depth estimator or load depth/LiDAR-derived proxy.
4. Associate detections over time with a tracker.
5. Project detections into approximate BEV coordinates.
6. Render overlays and replay artifacts.
7. Evaluate metrics.
8. Save artifacts and report outputs.

Minimum command:

```bash
uv run apl-run-scene --config configs/nuscenes_mini.yaml --scene 0
```

Expected outputs:

```text
data/artifacts/runs/<run_id>/
  config.yaml
  metrics.json
  detections.jsonl
  tracks.jsonl
  depth_summary.jsonl
  replay.rrd
  overlay.mp4
  bev.mp4
```

## 9. Model Plan

### 9.1 Detection

Start with pretrained detection, not custom training.

Acceptable first models:

- YOLOv8/YOLOv11 style detector via Ultralytics.
- RT-DETR style detector if inference speed and quality are better.
- GroundingDINO only for exploration, not as the main benchmark path.

Deliverables:

- Model wrapper with normalized outputs.
- Confidence threshold configuration.
- Class mapping per dataset.
- Runtime benchmark: frames per second, p50/p95 latency.

### 9.2 Depth

Start with pretrained monocular depth.

Options:

- Depth Anything style model.
- MiDaS style model.
- Dataset/LiDAR-derived sparse depth for sanity checks where available.

Deliverables:

- Depth map export.
- Depth overlay video.
- Per-detection approximate distance estimate.
- Failure cases where monocular depth breaks.

### 9.3 Tracking

Start with a robust simple tracker.

Options:

- ByteTrack adapter.
- SORT/Kalman baseline.
- Custom lightweight Rust/Python Kalman implementation for learning value.

Deliverables:

- Stable track IDs.
- Track lifetime stats.
- ID switch count where labels allow it.
- Visual tracks in replay.

### 9.4 BEV Projection

The v1 BEV does not need perfect 3D detection. It should be honest:

- Use calibration when available.
- Estimate approximate ground-plane positions from 2D box bottom points plus
  depth.
- Label projection as approximate.
- Include failure examples.

Deliverables:

- Top-down map with ego vehicle, object positions, object trails, and distance
  rings.
- Side-by-side camera and BEV demo export.

## 10. Research Questions

The report should answer a few concrete questions:

1. How useful is monocular depth for approximate BEV projection?
2. How much does detection confidence threshold affect track stability?
3. How do different depth models change distance estimates?
4. Which object classes are most failure-prone?
5. What are the main sources of tracking ID switches?
6. How much latency does each stage add?

## 11. Experiments And Ablations

Required v1 experiments:

### 11.1 Detector Threshold Ablation

Run at confidence thresholds:

- `0.25`
- `0.40`
- `0.55`
- `0.70`

Measure:

- Detection count per frame.
- Track fragmentation.
- Approximate false positive rate from visual audit.
- Runtime.

### 11.2 Depth Model Ablation

Compare at least two depth modes:

- Pretrained monocular depth model.
- Dataset/LiDAR-derived sparse or proxy depth where available.

Measure:

- Relative distance stability across frames.
- BEV projection stability.
- Qualitative failure cases.

### 11.3 Tracker Ablation

Compare:

- SORT/Kalman baseline.
- ByteTrack or similar association strategy.

Measure:

- Track count.
- Mean track length.
- ID switches when ground truth is available.
- Visual clarity.

### 11.4 Runtime Ablation

Measure:

- Detection latency.
- Depth latency.
- Tracking latency.
- Rendering/export latency.
- End-to-end per-frame latency.

## 12. UX And Demo Requirements

The project should ship a viewer/replay experience, not only notebooks.

### 12.1 Replay Viewer

The replay viewer should show:

- Camera frame.
- Detection boxes.
- Track IDs.
- Depth overlay toggle.
- BEV map.
- Metrics panel.
- Timeline scrubber.

Implementation options:

1. Rerun-first: fastest path to polished robotics/CV replay.
2. Custom Rust/WGPU viewer: more impressive but higher scope.
3. Hybrid: export Rerun recordings for v1, then build a custom Rust viewer as
   v2.

Recommendation:

- v1: Rerun recordings from Python and Rust.
- v2: custom Rust/WGPU viewer if the Rerun demo is not visually distinctive
  enough.

### 12.2 Demo Video

Export:

- `reports/demo/autonomous_perception_lab_60s.mp4`
- `reports/demo/autonomous_perception_lab_short.gif`
- `reports/demo/thumbnail.png`

Video structure:

1. Raw driving frame.
2. Detections appear.
3. Depth overlay fades in.
4. Track IDs persist across frames.
5. BEV projection appears beside camera.
6. Failure case and benchmark card.
7. Final architecture diagram.

## 13. Development Milestones

### Milestone 0: Project Skeleton

Goal:

Create repo structure, package tooling, CI, and placeholder commands.

Tasks:

- Initialize Git repository.
- Add Python packaging with `uv`.
- Add Rust workspace with `Cargo.toml`.
- Add `ruff`, `mypy` or `pyright`, `pytest`.
- Add GitHub Actions CI.
- Add README quickstart.
- Add `.gitignore` for datasets and artifacts.

Exit criteria:

- `uv run pytest` passes.
- `cargo test` passes.
- CI passes on an empty smoke test.

### Milestone 1: Dataset Fetch And Verification

Goal:

Make dataset setup reproducible.

Tasks:

- Write `scripts/fetch_nuscenes_mini.sh`.
- Write `scripts/verify_data.py`.
- Add `.env.example`.
- Add dataset root configuration.
- Add first notebook for dataset exploration.
- Implement `NuScenesAdapter`.
- Implement `KittiAdapter` skeleton.

Exit criteria:

- `uv run python scripts/verify_data.py --dataset nuscenes-mini` confirms
  required files.
- `uv run apl-list-scenes --dataset nuscenes-mini` prints available scenes.
- Tests cover missing-data error messages.

### Milestone 2: Baseline Perception Pipeline

Goal:

Run object detection and depth on one scene.

Tasks:

- Add detector wrapper.
- Add depth wrapper.
- Normalize model outputs.
- Save detections/depth summaries to artifacts.
- Render camera overlay video.

Exit criteria:

- `uv run apl-run-scene --config configs/nuscenes_mini.yaml --scene 0`
  produces `overlay.mp4`.
- Detection JSONL has frame index, class, confidence, bbox, and model metadata.
- Depth summaries include min/max/mean and per-detection distance estimates.

### Milestone 3: Tracking And BEV

Goal:

Add temporal identity and approximate top-down projection.

Tasks:

- Implement tracker baseline.
- Add ByteTrack adapter or equivalent.
- Implement calibration utilities.
- Implement approximate BEV projection.
- Render side-by-side camera and BEV video.

Exit criteria:

- Track IDs persist for visible vehicles across multiple frames.
- `bev.mp4` is generated.
- Geometry functions have unit tests with synthetic calibration fixtures.
- The report clearly states projection limitations.

### Milestone 4: Evaluation And Ablations

Goal:

Turn the project from a demo into a research artifact.

Tasks:

- Add metric computation.
- Add threshold/depth/tracker/runtime ablation configs.
- Add `apl-run-benchmark`.
- Save metrics to `reports/metrics`.
- Generate plots.
- Add failure case screenshots.

Exit criteria:

- `uv run apl-run-benchmark --config configs/nuscenes_mini.yaml` produces a
  metrics summary.
- Report includes tables and figures.
- At least five failure cases are documented.

### Milestone 5: Rust/Rerun Replay Layer

Goal:

Show systems range and build a polished replay artifact.

Tasks:

- Define a replay schema.
- Write replay artifacts from Python.
- Add Rust crate that reads replay artifacts.
- Log scenes to Rerun or render via WGPU.
- Add performance benchmark for replay loading/rendering.

Exit criteria:

- `cargo run -p replay_viewer -- data/artifacts/runs/<run_id>` opens or exports
  a replay.
- `cargo test` covers replay parsing.
- Demo video uses replay output, not notebook screenshots.

### Milestone 6: Packaging And Portfolio Launch

Goal:

Make the project public and portfolio-ready.

Tasks:

- Polish README.
- Add architecture diagram.
- Add paper-style report.
- Add demo video.
- Add reproducibility section.
- Add known limitations.
- Publish GitHub repo.
- Add project row to portfolio replacing weaker entries.
- Add resume bullet.

Exit criteria:

- A reviewer can run the smoke pipeline locally.
- Portfolio links to the repo and demo video.
- Resume includes a concise, truthful project bullet.
- LinkedIn/X post assets are ready.

## 14. Data Fetching Plan

### 14.1 Environment Setup

```bash
cd ~/projects/autonomous-perception-lab
cp .env.example .env
```

Example `.env`:

```bash
DATA_ROOT=/path/to/datasets/autonomous-perception-lab
NUSCENES_ROOT=/path/to/datasets/autonomous-perception-lab/nuscenes
KITTI_ROOT=/path/to/datasets/autonomous-perception-lab/kitti
```

### 14.2 nuScenes Mini

Because nuScenes may require login/registration for dataset download, the script
should support two modes:

1. Verify an already downloaded copy.
2. Guide the user to the official download page when credentials/session are
   required.

Expected commands:

```bash
scripts/fetch_nuscenes_mini.sh
uv run python scripts/verify_data.py --dataset nuscenes-mini
```

The fetch script should never hardcode private credentials.

### 14.3 KITTI

KITTI can be fetched from official sources or mirrors depending on availability.
The project should document which subsets are required:

- Object detection labels/images/calibration.
- Tracking sequences if tracking evaluation is enabled.

Expected commands:

```bash
scripts/fetch_kitti_sample.sh
uv run python scripts/verify_data.py --dataset kitti-smoke
```

### 14.4 Tiny Fixtures

To keep CI fast, create tiny synthetic fixtures:

```text
tests/fixtures/tiny_scene/
  frame_000.png
  frame_001.png
  calibration.json
  detections.jsonl
```

These fixtures should be generated by script or committed only if license-safe.

## 15. Testing Strategy

### 15.1 Python Tests

Run:

```bash
uv run pytest
```

Required tests:

- Dataset adapter parses scene/frame metadata.
- Missing dataset paths fail with helpful messages.
- Calibration projection handles known synthetic points.
- BEV conversion is deterministic.
- Tracker keeps IDs stable in simple synthetic cases.
- Metric functions return expected values on tiny fixtures.
- Pipeline smoke test runs on tiny fixture without downloading real datasets.

### 15.2 Rust Tests

Run:

```bash
cargo test
```

Required tests:

- Replay schema parses valid artifact.
- Replay parser rejects malformed artifact.
- Geometry structs serialize/deserialize correctly.
- Optional ONNX/Rerun feature gates compile.

### 15.3 Integration Tests

Run:

```bash
scripts/run_smoke.sh
```

Smoke test should:

- Use tiny fixture or one local mini scene.
- Run detector in mocked or lightweight mode.
- Produce artifact directory.
- Validate JSONL schemas.
- Validate videos or replay files exist.

### 15.4 Visual Regression Checks

Visual output should be manually reviewed for v1, with optional automated checks:

- Confirm video frame count is nonzero.
- Confirm overlay contains non-background pixels.
- Confirm BEV output is not blank.
- Confirm track IDs appear across frames.

## 16. CI Requirements

GitHub Actions should run:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all
scripts/run_smoke.sh --fixture tiny
```

CI must not download large datasets.

## 17. Deployment And Publishing

### 17.1 GitHub Repository

Repository should include:

- README.
- Setup instructions.
- Dataset instructions.
- Demo video link.
- Report.
- Reproducibility commands.
- Limitations.
- License.

Do not commit:

- Raw datasets.
- Large model weights unless license allows and Git LFS is configured.
- Generated videos larger than GitHub-friendly size.

### 17.2 Demo Hosting

Recommended deployment options:

1. GitHub README with embedded demo GIF and linked MP4.
2. Hugging Face Space for a lightweight visual demo, if model/runtime size is
   reasonable.
3. Static portfolio page linking to video, report, and repo.
4. Optional Rerun recording artifact for local replay.

Minimum deployment:

- Public GitHub repo.
- Public demo video.
- Portfolio project row.
- Resume bullet.

### 17.3 Portfolio Integration

Replace:

- `FIFA Momentum Tracker`
- `X Post Scraper`

With:

- `Autonomous Perception Lab`

If a second replacement is needed, keep `Maritime Perception MVP` and add a
separate `Rust Vision Inference Runtime` later.

Portfolio row:

```ts
{
  name: "Autonomous Perception Lab",
  year: "2026",
  href: "https://github.com/OgnjenAdzic28/autonomous-perception-lab",
}
```

## 18. Documentation Requirements

Required docs:

- `README.md`: high-level project, demo, quickstart.
- `docs/PRD.md`: this document.
- `docs/DATA.md`: dataset setup and licensing notes.
- `docs/MODELS.md`: model choices and export steps.
- `docs/EVALUATION.md`: metrics and benchmark definitions.
- `reports/paper.md`: paper-style final report.

Paper-style report structure:

```text
Title
Abstract
1. Introduction
2. Dataset And Setup
3. Method
4. Experiments
5. Results
6. Failure Analysis
7. Runtime And Systems Notes
8. Limitations
9. Future Work
References
```

## 19. Risks And Mitigations

### Risk: Dataset setup takes too long

Mitigation:

- Start with nuScenes mini.
- Add tiny fixtures.
- Make dataset verification scripts early.

### Risk: Project becomes a wrapper around existing models

Mitigation:

- Add ablations.
- Add geometry and BEV projection.
- Add tracking comparison.
- Add Rust replay layer.
- Write serious failure analysis.

### Risk: Results look visually messy

Mitigation:

- Prioritize replay/export quality.
- Use consistent color palette.
- Export clean side-by-side videos.
- Manually curate one strong demo scene.

### Risk: Scope gets too large

Mitigation:

- Treat custom Rust/WGPU viewer as v2.
- Use Rerun for v1 replay.
- Use pretrained models first.
- Keep training/fine-tuning optional.

### Risk: Hardware limits

Mitigation:

- Support CPU mode for smoke tests.
- Cache model outputs.
- Run heavy experiments only on selected scenes.
- Document machine specs with benchmark results.

## 20. Acceptance Checklist

Use this checklist before calling the project portfolio-ready:

- [ ] Repo initializes cleanly on a new machine.
- [ ] Dataset instructions are complete.
- [ ] `nuScenes mini` scene runs end to end.
- [ ] KITTI adapter supports at least one sample/split.
- [ ] Detection overlay video exists.
- [ ] Depth overlay video exists.
- [ ] Tracking IDs persist across frames.
- [ ] BEV replay exists.
- [ ] Metrics JSON is generated.
- [ ] Ablation tables exist.
- [ ] At least five failure cases are documented.
- [ ] Rust replay crate runs or exports a replay artifact.
- [ ] Python tests pass.
- [ ] Rust tests pass.
- [ ] CI smoke test passes.
- [ ] README has quickstart and demo media.
- [ ] Paper-style report is complete.
- [ ] Portfolio row is updated.
- [ ] Resume bullet is updated.
- [ ] LinkedIn/X demo clip is ready.

## 21. Recommended First Implementation Sprint

Sprint duration:

- 3 to 5 focused days.

Sprint goal:

Get from zero to one polished nuScenes mini replay.

Tasks:

1. Initialize Python/Rust repo.
2. Add nuScenes mini verification.
3. Load one camera stream.
4. Run pretrained detector.
5. Run pretrained depth model.
6. Add simple tracker.
7. Export camera overlay and basic BEV.
8. Write first README demo section.

Do not start KITTI, custom Rust viewer, or extra models until this sprint works.

## 22. Final Definition Of Done

The project is done when a reviewer can:

1. Open the repo.
2. Watch a polished demo video.
3. Read the report and understand the method.
4. Run a tiny smoke test without downloading large data.
5. Follow dataset instructions to reproduce a real scene.
6. See Python ML work, Rust/systems work, tests, benchmarks, and honest failure
   analysis in one coherent project.

