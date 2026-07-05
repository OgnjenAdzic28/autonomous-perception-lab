# Deployment

The repository includes a lightweight Hugging Face Space package under
`deploy/huggingface_space/`.

Live Space: <https://huggingface.co/spaces/OgnjenAdzic28/autonomous-perception-lab>

The Space serves generated demo artifacts from the real KITTI YOLO run and also
offers a short-video upload tab for live YOLO inference. The hosted upload path
runs only 2D YOLO annotations on CPU; calibrated KITTI sparse depth, tracking,
and benchmark metrics remain precomputed artifacts from the local pipeline.

## Local Space Test

```bash
uv pip install -r deploy/huggingface_space/requirements.txt
uv run python deploy/huggingface_space/app.py
```

## Regenerate Space Assets

```bash
scripts/run_real_kitti.sh
cp reports/demo/autonomous_perception_lab_60s.mp4 deploy/huggingface_space/assets/demo.mp4
cp reports/demo/autonomous_perception_lab_short.gif deploy/huggingface_space/assets/demo.gif
cp reports/demo/thumbnail.png deploy/huggingface_space/assets/thumbnail.png
cp reports/figures/kitti_tracking_yolo_overlay_frame0.png deploy/huggingface_space/assets/overlay_frame0.png
cp data/artifacts/runs/kitti_tracking_yolo/metrics.json deploy/huggingface_space/assets/metrics.json
cp reports/metrics/kitti_tracking_yolo_analysis.md deploy/huggingface_space/assets/analysis.md
cp data/artifacts/runs/kitti_tracking_yolo/detections.jsonl deploy/huggingface_space/assets/detections.jsonl
cp data/artifacts/runs/kitti_tracking_yolo/tracks.jsonl deploy/huggingface_space/assets/tracks.jsonl
```

## Publish To Hugging Face

Requires a Hugging Face token with write access:

```bash
uv pip install huggingface_hub
hf auth login
hf repos create OgnjenAdzic28/autonomous-perception-lab \
  --type space \
  --space-sdk gradio \
  --public \
  --exist-ok
hf upload OgnjenAdzic28/autonomous-perception-lab \
  deploy/huggingface_space \
  . \
  --repo-type space
```

Do not commit raw KITTI files, model weights, or large generated experiment
folders.
