# 07_vggt_omega_av2 — static AV2 render with VGGT-Omega

Pipeline per scene: `download` (AV2 log via rclone) → `render` (sliding-window VGGT-Omega render with every
dynamic-category object masked out) → `save_pairs` (checks outputs) → `cleanup` (uploads to S3 and deletes local data).

## Setup

```bash
git clone --recursive -b master git@github.com:ArseniiShirokov/videogen_data.git
cd videogen_data
conda env create -f vggt-omega/env.yml          # env name: vggt_omega
conda activate vggt_omega
pip install -e "vggt-omega[av2,sam2]"
```

- Checkpoint: `vggt-omega/weights/vggt_omega_1b_512.pt` (not in git). On the cluster, copy or symlink it from
  `/home/jovyan/users/shirokov/videogen_data/vggt-omega/weights/`.
- `skyseg.onnx` and the SAM2 model (`facebook/sam2.1-hiera-base-plus`) are downloaded from Hugging Face on first run.
- rclone (`~/.config/rclone/rclone.conf`) needs `s3-cloud` (reads AV2) and `s3-av` (receives results in `cleanup`).
- The run scripts do `source /workspace/chuser $CHUSER` and `conda activate $CONDA_ENV`, so set both to your own values.

Render settings live in `vggt-omega/configs/render_pipeline_datagen.yaml`. `min_box_displacement_m: 0.0` is what
removes all dynamic objects, including parked ones.

## Run

```bash
# one scene, no Ray; skip cleanup to keep results locally
./run_jobs/run_vggt_omega_av2_one_scene.sh val <scene_uuid> --steps download render save_pairs

# same on a 1-GPU cloud job
python run_jobs/run_vggt_omega_av2_one_scene_job.py val <scene_uuid>

# all scenes: write configs, then submit the Ray job (5 x 8 GPU)
GENERATE_ONLY=1 ./run_jobs/run_vggt_omega_av2.sh
python run_jobs/run_vggt_omega_av2_job.py
```

Results: `data/07_vggt_omega_av2/<config_id>/outputs/render_test/scenes/<log_id>/` contains `rgb/*.jpg`,
`depth/*.npz`, `scene_render.mp4` and `comparison.gif`. After `cleanup` they are in
`s3-av:our-datasets/videogen_data/07_vggt_omega_av2/<log_id>/`.
