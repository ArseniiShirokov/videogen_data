"""Submit a 1-GPU cloud job for one VGGT-Omega AV2 multi-camera scene: python run_vggt_omega_av2_multicam_one_scene_job.py val <scene_uuid>."""

import sys
from pathlib import Path

import client_lib

REGION = "SR008"
INSTANCE_TYPE = "a100plus.1gpu.80vG.12C.244G"
N_WORKERS = 1
BASE_IMAGE = "cr.ai.cloud.ru/aicloud-base-images/cuda12.3-torch2-py310:0.0.37"
STEPS = "download render save_pairs"

RUN_SH = Path(__file__).resolve().parent / "run_vggt_omega_av2_multicam_one_scene.sh"

if len(sys.argv) != 3:
    sys.exit("Usage: python run_vggt_omega_av2_multicam_one_scene_job.py train|val <scene_uuid>")
split, scene = sys.argv[1], sys.argv[2]

job = client_lib.Job(
    base_image=BASE_IMAGE,
    script=f"bash {RUN_SH} {split} {scene} --steps {STEPS}",
    region=REGION,
    instance_type=INSTANCE_TYPE,
    n_workers=N_WORKERS,
    type="binary",
    processes_per_worker=1,
    job_desc=f"vggt_omega_av2_multicam one scene {scene[:8]}",
)

print(job.submit())
