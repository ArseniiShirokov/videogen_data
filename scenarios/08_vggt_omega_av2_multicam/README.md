# 08_vggt_omega_av2_multicam — multi-camera static AV2 render with VGGT-Omega

Same idea as `07_vggt_omega_av2`, but several cameras at once: for every sliding window the frames of
`ring_front_left`, `ring_front_center` and `ring_front_right` go through VGGT-Omega as one sequence,
get one metric scale from LiDAR, are masked (sky + every dynamic-category object), fused into a single
static point cloud and rendered into **each** camera at the pose of the next frame. Side cameras fill
what the front camera does not see and vice versa, so there is no need to run 07 three times.

Pipeline per scene: `download` (AV2 log via rclone, only the rendered cameras) → `render`
(`vggt_omega.av2.multicam_render_pipeline`) → `save_pairs` (checks outputs) → `cleanup` (uploads to S3,
deletes local data; render outputs are kept locally if the upload fails).

## Setup

Same as 07 (env `vggt_omega`, checkpoint `vggt-omega/weights/vggt_omega_1b_512.pt`, rclone remotes
`s3-cloud` + `s3-av`, `CHUSER` / `CONDA_ENV`).

## Settings

Template: `vggt-omega/configs/render_pipeline_datagen_multicam.yaml`; `render.pipeline_overrides` in
`base.yaml` (or a job config) is merged on top. Main keys:

- `cameras` — any AV2 ring cameras; `reference_camera` defines the frame grid (`target_fps`) and the ego
  frame the cloud is fused in. Other cameras are paired to it by nearest timestamp
  (`max_sync_offset_ms`, AV2 ring cameras are ~12 ms apart).
- `crop_bottom` — per-camera hood crop in native pixels (only `ring_front_center` needs it).
- `joint_inference` — `true`: one VGGT pass over all cameras (different aspect ratios are padded to a
  common size and cropped back), one shared LiDAR scale; `false`: one pass + one scale per camera.
- `min_box_displacement_m: 0.0` removes all dynamic objects, including parked ones.

## Run on this machine (no Ray)

`run_jobs/run_vggt_omega_av2_multicam_local.sh` does `source /home/jovyan/chuser $CHUSER` (default
`glazkov`), activates `$CONDA_ENV` (default `vggt_omega`) and runs `scripts/run_multicam_local.py`:
scenes are listed and downloaded from rclone remote `avteam` (the local
`/home/jovyan/datasets/self-driving/argoverse2/sensor` copy is incomplete), several workers per GPU
(~9 GB GPU memory each), finished scenes are marked in `data/08_vggt_omega_av2_multicam/_done/` and
skipped on restart.

```bash
./run_jobs/run_vggt_omega_av2_multicam_local.sh val --limit 5          # first 5 val scenes
./run_jobs/run_vggt_omega_av2_multicam_local.sh train val              # everything (resumable)
./run_jobs/run_vggt_omega_av2_multicam_local.sh val --scenes <uuid> --frame-end 30   # smoke test
./run_jobs/run_vggt_omega_av2_multicam_local.sh val --upload-remote <remote> --upload-path <path>
```

Results: `data/08_vggt_omega_av2_multicam/results/<log_id>/` (~450 MB per scene), or
`<remote>:<path>/<log_id>/` with `--upload-remote`. New scenes are not started below
`--min-free-gb` (30) of free disk. Per-scene logs: `_logs/`, failed scenes: `failed.txt`.

## Run on the cloud

```bash
# one scene, no Ray; skip cleanup to keep results locally
./run_jobs/run_vggt_omega_av2_multicam_one_scene.sh val <scene_uuid> --steps download render save_pairs

# same on a 1-GPU cloud job
python run_jobs/run_vggt_omega_av2_multicam_one_scene_job.py val <scene_uuid>

# all scenes: write configs, then submit the Ray job (5 x 8 GPU)
GENERATE_ONLY=1 ./run_jobs/run_vggt_omega_av2_multicam.sh
python run_jobs/run_vggt_omega_av2_multicam_job.py
```

Speed: ~10 s per window on one A100 (3 cameras × 8 frames), i.e. ~25 min for a 15 s log.

## Outputs

`data/08_vggt_omega_av2_multicam/<config_id>/outputs/render_test/scenes/<log_id>/`:

```
frames.json                 # per camera: crop, render-grid K, ego_SE3_cam;
                            # per window: render timestamp, GT image path, city_SE3_ego,
                            # merged timestamps, metric scale, number of fused points
<camera>/rgb/NNNN.jpg       # render of the fused static cloud, NNNN = window index
<camera>/depth/NNNN.npz     # rendered depth (key "depth", meters, NaN = empty)
<camera>/scene_render.mp4
<camera>/comparison.gif     # GT | render
```

Render resolution is the VGGT grid of that camera (512 on the long side: 432×512 for the front
camera, 512×384 for the side ones). After `cleanup` everything is in
`s3-av:our-datasets/videogen_data/08_vggt_omega_av2_multicam/<log_id>/`.
