"""
Pipeline for scenario 08_vggt_omega_av2_multicam.

End-to-end order: download → render → save_pairs → cleanup.

Downloads an Argoverse 2 log (only the cameras that are rendered), runs
``vggt_omega.av2.multicam_render_pipeline`` which fuses all cameras of a sliding window into one
static point cloud and renders it into every camera, uploads
``outputs/render_test/scenes/<log_id>/`` to S3, then deletes local intermediates.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import yaml

from lib.base_pipeline import BasePipeline

RENDER_CONFIG_NAME = "vggt_multicam_render_config.yaml"


class Pipeline(BasePipeline):

    @property
    def _scene(self) -> str:
        scene = self.param("download", "scene")
        if not scene:
            raise ValueError("download.scene must be set in the job config")
        return scene

    @property
    def _vggt_dir(self) -> Path:
        return self.config.repo_root / self.param("render", "vggt_omega_dir", default="vggt-omega")

    @property
    def _render_output_root(self) -> Path:
        subdir = self.param("render", "output_subdir", default="outputs/render_test")
        return self.config.data_root / subdir

    @property
    def _scene_output_dir(self) -> Path:
        return self._render_output_root / "scenes" / self._scene

    @property
    def _checkpoint(self) -> Path:
        checkpoint = self.param("render", "checkpoint")
        if not checkpoint:
            raise ValueError("render.checkpoint must be set in base.yaml or job config")
        path = Path(checkpoint).expanduser()
        if not path.is_absolute():
            path = self.config.repo_root / path
        return path.resolve()

    @property
    def _overrides(self) -> dict:
        return dict(self.param("render", "pipeline_overrides", default=None) or {})

    def _render_config(self) -> dict:
        """Template from vggt-omega + base.yaml overrides + per-job paths."""
        template_rel = self.param(
            "render", "pipeline_config", default="configs/render_pipeline_datagen_multicam.yaml"
        )
        template_path = self._vggt_dir / template_rel
        if not template_path.is_file():
            raise FileNotFoundError(f"VGGT pipeline config template not found: {template_path}")

        cfg = copy.deepcopy(yaml.safe_load(template_path.read_text()) or {})
        cfg.update(self._overrides)
        cfg["scene"] = {**(cfg.get("scene") or {}), "log_id": self._scene}
        cfg["data_root"] = str(self.config.raw_dir.resolve())
        cfg["output_dir"] = str(self._render_output_root.resolve())
        cfg["cache_dir"] = str((self.config.data_root / "cache" / self._scene).resolve())
        cfg["checkpoint"] = str(self._checkpoint)
        return cfg

    def _cameras(self) -> list[str]:
        return list(self._render_config()["cameras"])

    def _download_remote(self) -> str | None:
        return self.param("download", "remote", default=None) or self.param("remote", default=None)

    def _cleanup_remote(self) -> str | None:
        return self.param("cleanup", "remote", default=None) or self.param("remote", default=None)

    def download(self) -> None:
        remote = self._download_remote()
        if not remote:
            raise ValueError("Set download.remote (or top-level remote) for rclone source")

        src_path = self.param("download", "src_path")
        split = self.param("download", "split", default=None)
        full_path = f"{src_path.rstrip('/')}/{split}/{self._scene}"
        flags = list(self.param("download", "flags", default=[]))
        if self.param("download", "only_render_cameras", default=True):
            # rclone applies filters in order: keep the rendered cameras, drop every other camera.
            flags += [f"--filter=+ sensors/cameras/{camera}/**" for camera in self._cameras()]
            flags += ["--filter=- sensors/cameras/**"]

        # AV2SensorDataLoader expects ``data_root/<log_id>/`` (not a flat raw tree).
        scene_dest = self.config.raw_dir / self._scene
        scene_dest.mkdir(parents=True, exist_ok=True)

        self.log.info(f"Scene  : {self._scene}")
        self.log.info(f"Split  : {split}")
        self.log.info(f"Source : {remote}:{full_path}")
        self.log.info(f"Dest   : {scene_dest}")
        self.rclone_copy(remote, full_path, scene_dest, flags)

    def render(self) -> None:
        vggt_dir = self._vggt_dir
        if not vggt_dir.is_dir():
            raise FileNotFoundError(f"vggt-omega repo not found: {vggt_dir}")
        scene_dir = self.config.raw_dir / self._scene
        if not scene_dir.is_dir():
            raise FileNotFoundError(f"Downloaded scene not found: {scene_dir}")

        cfg = self._render_config()
        config_path = self.config.data_root / RENDER_CONFIG_NAME
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(yaml.dump(cfg, default_flow_style=False, sort_keys=False), encoding="utf-8")

        script = self.param("render", "render_script", default="scripts/run_av2_multicam_datagen_render.sh")
        self.log.info(f"VGGT config : {config_path}")
        self.log.info(f"  cameras   : {cfg['cameras']} (reference {cfg['reference_camera']})")
        self.log.info(f"  data_root : {cfg['data_root']}")
        self.log.info(f"  outputs   : {self._scene_output_dir}")
        self.sh(
            f"bash {script}",
            cwd=vggt_dir,
            env_extra={
                "PIPELINE_CONFIG": str(config_path.resolve()),
                "GPU": str(self.param("render", "gpu", default="0")),
            },
        )

    def save_pairs(self) -> None:
        """Validate render outputs under ``outputs/render_test/scenes/<log_id>/<camera>/``."""
        scene_dir = self._scene_output_dir
        meta_path = scene_dir / "frames.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing {meta_path}")
        n_windows = len(json.loads(meta_path.read_text())["windows"])

        for camera in self._cameras():
            camera_dir = scene_dir / camera
            n_rgb = sum(1 for p in (camera_dir / "rgb").glob("*.jpg") if p.is_file())
            n_depth = sum(1 for p in (camera_dir / "depth").glob("*.npz") if p.is_file())
            if n_rgb != n_windows or n_depth != n_windows:
                raise FileNotFoundError(
                    f"{camera_dir}: expected {n_windows} rgb/depth frames, got {n_rgb} rgb / {n_depth} depth"
                )
            if not (camera_dir / "scene_render.mp4").is_file():
                raise FileNotFoundError(f"Missing {camera_dir / 'scene_render.mp4'}")
            self.log.info(f"{camera}: {n_rgb} rgb + {n_depth} depth frames")
        self.log.info(f"frames.json: {n_windows} windows")

    def cleanup(self) -> None:
        remote = self._cleanup_remote()
        dest_path = self.param("cleanup", "dest_path")
        flags = self.param("cleanup", "flags", default=[])
        delete_local = self.param("cleanup", "delete_after_upload", default=True)
        delete_job_cfg = self.param("cleanup", "delete_job_config", default=False)

        upload_ok = False
        upload_wanted = bool(remote and dest_path)
        try:
            if not upload_wanted:
                self.log.warning("cleanup: cleanup.remote / dest_path not configured; skipping upload")
            else:
                scene_dir = self._scene_output_dir
                if not scene_dir.is_dir():
                    raise FileNotFoundError(f"Nothing to upload: missing {scene_dir}")
                remote_dest = f"{dest_path.rstrip('/')}/{self._scene}"
                self.log.info(f"Uploading scene render -> {remote}:{remote_dest}/")
                self._rclone_copy(scene_dir, remote, remote_dest, flags)
                upload_ok = True
        except Exception:
            self.log.exception("cleanup: S3 upload phase failed")
        finally:
            if delete_local:
                # Raw data and caches can be re-downloaded / recomputed; render outputs are kept
                # locally when they did not reach S3.
                self._cleanup_local(keep_outputs=not upload_ok)
            if upload_ok:
                self._delete_job_config_yaml(delete_job_cfg)
        if upload_wanted and not upload_ok:
            # Fail the job so the scene is not counted as done (outputs are still on local disk).
            raise RuntimeError(f"cleanup: upload of {self._scene_output_dir} failed")
        self.log.info("cleanup complete")

    def _rclone_copy(self, local_src: Path, remote: str, remote_dest_path: str, flags: list[str] | None) -> None:
        cmd = ["rclone"]
        rclone_conf = self.param("rclone_config")
        if rclone_conf:
            conf_path = Path(rclone_conf).expanduser()
            if not conf_path.is_absolute():
                conf_path = self.config.repo_root / conf_path
            cmd.extend(["--config", str(conf_path)])
        cmd.extend(["copy", str(local_src), f"{remote}:{remote_dest_path}"])
        if flags:
            cmd.extend(flags)
        self.sh(cmd)

    def _cleanup_local(self, *, keep_outputs: bool) -> None:
        self.log.info("Deleting local intermediates ...")
        names = ["raw", "rendered", "pairs", "logs", "cache"]
        if keep_outputs:
            self.log.warning(f"Upload failed: keeping {self._render_output_root}")
        else:
            names.append("outputs")
        for name in names:
            d = self.config.data_root / name
            if d.is_dir():
                self.log.info(f"  rm -rf {d}")
                shutil.rmtree(d, ignore_errors=True)
        cfg = self.config.data_root / RENDER_CONFIG_NAME
        if cfg.is_file():
            cfg.unlink(missing_ok=True)

    def _delete_job_config_yaml(self, enabled: bool) -> None:
        if not enabled or not self.config.job_config_path:
            return
        p = self.config.job_config_path
        cfg_root = self.config.repo_root / "scenarios" / self.config.scenario / "configs"
        try:
            p.resolve().relative_to(cfg_root.resolve())
        except ValueError:
            self.log.warning(f"cleanup: not deleting config outside scenario configs/: {p}")
            return
        if p.is_file():
            self.log.info(f"Removing job config {p}")
            p.unlink(missing_ok=True)
