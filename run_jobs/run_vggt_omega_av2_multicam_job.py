"""Submit a cloud job: VGGT-Omega AV2 multi-camera render on a Ray cluster (``run_vggt_omega_av2_multicam.sh``)."""

from pathlib import Path

import client_lib

RUN_SH = Path(__file__).resolve().parent / "run_vggt_omega_av2_multicam.sh"

REGION = "SR008"
INSTANCE_TYPE = "a100plus.8gpu.80vG.96C.1456G"
N_WORKERS = 5
BASE_IMAGE = "cr.ai.cloud.ru/aicloud-base-images/cuda12.3-torch2-py310:0.0.37"

job = client_lib.Job(
    base_image=BASE_IMAGE,
    script=f"bash {RUN_SH} --max-parallel 40",
    region=REGION,
    instance_type=INSTANCE_TYPE,
    n_workers=N_WORKERS,
    type="binary",
    processes_per_worker=1,
    job_desc="vggt_omega_av2_multicam",
)

print(job.submit())
