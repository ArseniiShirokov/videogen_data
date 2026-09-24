#!/usr/bin/env python3
"""
Run scenario 08_vggt_omega_av2_multicam on this machine without Ray.

Lists AV2 scenes on the rclone remote, then runs ``run.py`` (download → render → save_pairs →
cleanup) for every scene with several workers per GPU. Resumable: finished scenes get a marker in
``<data-dir>/08_vggt_omega_av2_multicam/_done/`` and are skipped on the next start.

Without ``--upload-remote`` results stay local and are moved to
``<data-dir>/08_vggt_omega_av2_multicam/results/<log_id>/``; with it they go to
``<upload-remote>:<upload-path>/<log_id>/`` and only the marker stays local. New scenes are not
started when free disk drops below ``--min-free-gb``.

Examples:
  python scripts/run_multicam_local.py val --limit 5
  python scripts/run_multicam_local.py train val --workers-per-gpu 4
  python scripts/run_multicam_local.py val --scenes <uuid> --frame-end 30 --keep-failed
  python scripts/run_multicam_local.py val --upload-remote avteam --upload-path <bucket/path>
"""
from __future__ import annotations

import argparse
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENARIO = "08_vggt_omega_av2_multicam"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("splits", nargs="+", choices=("train", "val", "test"))
    p.add_argument("--scenes", nargs="+", help="Only these log ids (default: every scene of the splits)")
    p.add_argument("--limit", type=int, help="Process at most N not-yet-done scenes")
    p.add_argument("--gpus", help="Comma-separated GPU ids (default: all from nvidia-smi)")
    p.add_argument("--workers-per-gpu", type=int, default=4, help="~9 GB of GPU memory per worker (default 4)")
    p.add_argument("--download-remote", default="avteam")
    p.add_argument("--upload-remote", help="rclone remote for results (default: keep results locally)")
    p.add_argument("--upload-path", help="Path on --upload-remote; results go to <path>/<log_id>/")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    p.add_argument("--min-free-gb", type=float, default=30.0)
    p.add_argument("--frame-end", type=int, help="Render only frames [0, N] (smoke tests)")
    p.add_argument("--keep-failed", action="store_true", help="Keep local data of failed scenes (debugging)")
    args = p.parse_args()
    if bool(args.upload_remote) != bool(args.upload_path):
        p.error("--upload-remote and --upload-path go together")
    return args


def list_gpus() -> list[str]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, check=True
    ).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def list_scenes(remote: str, src_path: str, split: str) -> list[str]:
    out = subprocess.run(
        ["rclone", "lsf", f"{remote}:{src_path.rstrip('/')}/{split}/", "--dirs-only"],
        capture_output=True, text=True, check=True,
    ).stdout
    return sorted(line.strip().rstrip("/") for line in out.splitlines() if line.strip())


def main() -> None:
    args = parse_args()
    base = yaml.safe_load((REPO_ROOT / "scenarios" / SCENARIO / "base.yaml").read_text())
    src_path = base["download"]["src_path"]

    root = args.data_dir.resolve() / SCENARIO
    done_dir, jobs_dir, logs_dir, results_dir = (root / n for n in ("_done", "_jobs", "_logs", "results"))
    for d in (done_dir, jobs_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    todo: list[tuple[str, str]] = []
    for split in args.splits:
        scenes = list_scenes(args.download_remote, src_path, split)
        if args.scenes:
            scenes = [s for s in scenes if s in set(args.scenes)]
        todo += [(split, s) for s in scenes if not (done_dir / f"{s}.json").exists()]
        print(f"{split}: {len(scenes)} scenes on {args.download_remote}")
    if args.limit is not None:
        todo = todo[: args.limit]
    gpus = args.gpus.split(",") if args.gpus else list_gpus()
    slots: queue.Queue[str] = queue.Queue()
    for gpu in gpus * args.workers_per_gpu:
        slots.put(gpu)
    print(f"{len(todo)} scenes to do | GPUs {gpus} x {args.workers_per_gpu} workers | data {root}")
    if args.upload_remote:
        print(f"results -> {args.upload_remote}:{args.upload_path}/<log_id>/")
    else:
        print(f"results -> {results_dir}/<log_id>/ (local)")

    stats = {"done": 0, "failed": 0, "skipped_disk": 0}
    failed: list[str] = []
    lock = threading.Lock()

    def run_scene(item: tuple[str, str]) -> None:
        split, scene = item
        if shutil.disk_usage(root).free / 2**30 < args.min_free_gb:
            with lock:
                stats["skipped_disk"] += 1
            return
        gpu = slots.get()
        config_id = f"{split}_{scene}"
        try:
            job = {
                "config_id": config_id,
                "data_dir": str(args.data_dir.resolve()),
                "download": {"split": split, "scene": scene, "remote": args.download_remote},
                "render": {"gpu": gpu},
                # dest_path null disables the upload in cleanup (outputs are then kept locally).
                "cleanup": {"remote": args.upload_remote, "dest_path": args.upload_path,
                            "delete_after_upload": not args.keep_failed},
            }
            if args.frame_end is not None:
                job["render"]["pipeline_overrides"] = {"frame_end": args.frame_end}
            job_path = jobs_dir / f"{config_id}.yaml"
            job_path.write_text(yaml.dump(job, sort_keys=False))

            start = time.time()
            with (logs_dir / f"{config_id}.log").open("w") as log:
                proc = subprocess.run(
                    [sys.executable, "run.py", SCENARIO, "--config", str(job_path),
                     "--steps", "download", "render", "save_pairs", "cleanup"],
                    cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT,
                )
            minutes = (time.time() - start) / 60
            job_root = root / config_id
            scene_out = job_root / "outputs" / "render_test" / "scenes" / scene
            if proc.returncode == 0 and not args.upload_remote:
                results_dir.mkdir(parents=True, exist_ok=True)
                shutil.rmtree(results_dir / scene, ignore_errors=True)
                shutil.move(str(scene_out), results_dir / scene)
            if proc.returncode == 0:
                # On failure cleanup has already dropped raw/cache (unless --keep-failed) and keeps
                # the outputs of a failed upload, so the job dir is left for inspection.
                shutil.rmtree(job_root, ignore_errors=True)

            with lock:
                if proc.returncode == 0:
                    stats["done"] += 1
                    (done_dir / f"{scene}.json").write_text(json.dumps(
                        {"split": split, "minutes": round(minutes, 1),
                         "results": f"{args.upload_remote}:{args.upload_path}/{scene}" if args.upload_remote
                         else str(results_dir / scene)}))
                    job_path.unlink(missing_ok=True)
                else:
                    stats["failed"] += 1
                    failed.append(scene)
                n = stats["done"] + stats["failed"]
                status = "ok" if proc.returncode == 0 else f"FAILED (log {logs_dir / f'{config_id}.log'})"
                print(f"[{n}/{len(todo)}] gpu{gpu} {split}/{scene} {minutes:.1f} min {status}", flush=True)
        finally:
            slots.put(gpu)

    with ThreadPoolExecutor(max_workers=len(gpus) * args.workers_per_gpu) as pool:
        list(pool.map(run_scene, todo))

    print(f"done {stats['done']}, failed {stats['failed']}, not started (disk < {args.min_free_gb} GB) {stats['skipped_disk']}")
    if failed:
        (root / "failed.txt").write_text("\n".join(failed) + "\n")
        print(f"failed scenes: {root / 'failed.txt'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
