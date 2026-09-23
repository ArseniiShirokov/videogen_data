"""
Pipeline for scenario 07_vggt_omega_av2.

End-to-end order: download → render → save_pairs → cleanup.

Downloads an Argoverse 2 log, runs ``vggt_omega.av2.render_pipeline`` with
``--skip-mask-precompute``, uploads ``outputs/render_test/scenes/<log_id>/`` to S3,
then deletes local intermediates.
"""
from __future__ import annotations

import copy
import shutil
from pathlib import Path

import yaml

from lib.base_pipeline import BasePipeline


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

    def _download_remote(self) -> str | None:
        return self.param("download", "remote", default=None) or self.param("remote", default=None)

    def _cleanup_remote(self) -> str | None:
        return self.param("cleanup", "remote", default=None) or self.param("remote", default=None)

    @property
    def _av2_data_root(self) -> Path:
        """Parent of ``<log_id>/`` — same tree as ``download()`` writes into ``raw/``."""
        return self.config.raw_dir

    @property
    def _cache_root(self) -> Path:
        return self.config.data_root / "cache"

    def _mask_cache_paths(self) -> dict[str, Path]:
        """Cache layout aligned with ``vggt_omega.av2.scene_masks``."""
        log_id = self._scene
        cache_root = self._cache_root
        return {
            "crop_cache_dir": cache_root / log_id / "crop",
            "sky_mask_cache_dir": cache_root / log_id / "sky_masks",
            # ``resolve_dynamic_mask_cache_dir`` appends ``/<log_id>/``.
            "dynamic_mask_cache_dir": cache_root / "dynamic_masks",
        }

    def _write_render_config(self) -> Path:
        """Emit per-job VGGT config with absolute paths to downloaded data and outputs."""
        template_rel = self.param(
            "render", "pipeline_config", default="configs/render_pipeline_datagen.yaml"
        )
        template_path = self._vggt_dir / template_rel
        if not template_path.is_file():
            raise FileNotFoundError(f"VGGT pipeline config template not found: {template_path}")

        cfg = copy.deepcopy(yaml.safe_load(template_path.read_text()) or {})
        raw_root = self._av2_data_root.resolve()
        output_root = self._render_output_root.resolve()
        cache_paths = self._mask_cache_paths()

        cfg["data_root"] = str(raw_root)
        cfg["output_dir"] = str(output_root)
        cfg["checkpoint"] = str(self._checkpoint)
        cfg["skip_mask_precompute"] = bool(
            self.param("render", "skip_mask_precompute", default=False)
        )
        cfg["crop_cache_dir"] = str(cache_paths["crop_cache_dir"].resolve())
        cfg["sky_mask_cache_dir"] = str(cache_paths["sky_mask_cache_dir"].resolve())
        cfg["dynamic_mask_cache_dir"] = str(cache_paths["dynamic_mask_cache_dir"].resolve())

        scene = dict(cfg.get("scene") or {})
        scene["log_id"] = self._scene
        for key in ("frame_start", "frame_end"):
            val = self.param("render", key, default=scene.get(key))
            if val is not None:
                scene[key] = val
        cfg["scene"] = scene

        out = self.config.data_root / "vggt_render_config.yaml"
        out.write_text(yaml.dump(cfg, default_flow_style=False, sort_keys=False), encoding="utf-8")
        self.log.info(f"VGGT config : {out}")
        self.log.info(f"  data_root           : {raw_root}")
        self.log.info(f"  log_id              : {self._scene}")
        self.log.info(f"  scene dir           : {raw_root / self._scene}")
        self.log.info(f"  output_dir          : {output_root}")
        self.log.info(f"  crop_cache_dir      : {cache_paths['crop_cache_dir']}")
        self.log.info(f"  sky_mask_cache_dir  : {cache_paths['sky_mask_cache_dir']}")
        self.log.info(
            f"  dynamic_mask_cache  : {cache_paths['dynamic_mask_cache_dir'] / self._scene}"
        )
        self.log.info(f"  scene outputs       : {self._scene_output_dir}")
        return out

    def _env(self, render_config: Path) -> dict[str, str]:
        raw_root = self._av2_data_root.resolve()
        cache_paths = self._mask_cache_paths()
        skip_precompute = bool(self.param("render", "skip_mask_precompute", default=False))
        env = {
            "LOG_ID": self._scene,
            "DATA_ROOT": str(raw_root),
            "OUTPUT_DIR": str(self._render_output_root.resolve()),
            "CHECKPOINT": str(self._checkpoint),
            "PIPELINE_CONFIG": str(render_config.resolve()),
            "CROP_CACHE_DIR": str(cache_paths["crop_cache_dir"].resolve()),
            "SKY_MASK_CACHE_DIR": str(cache_paths["sky_mask_cache_dir"].resolve()),
            "DYNAMIC_MASK_CACHE_DIR": str(cache_paths["dynamic_mask_cache_dir"].resolve()),
            "GPU": str(self.param("render", "gpu", default="0")),
            "DEVICE": str(self.param("render", "device", default="cuda")),
            "IMAGE_RESOLUTION": str(self.param("render", "image_resolution", default=512)),
            "TARGET_FPS": str(self.param("render", "target_fps", default=10.0)),
            "MERGE_FRAMES": str(self.param("render", "merge_frames", default=8)),
            "SLIDING_WINDOW": "1" if self.param("render", "sliding_window", default=True) else "0",
            "SKIP_MASK_PRECOMPUTE": "1" if skip_precompute else "0",
        }
        frame_start = self.param("render", "frame_start", default=None)
        frame_end = self.param("render", "frame_end", default=None)
        if frame_start is not None:
            env["FRAME_START"] = str(frame_start)
        if frame_end is not None:
            env["FRAME_END"] = str(frame_end)
        return env

    def download(self) -> None:
        remote = self._download_remote()
        if not remote:
            raise ValueError("Set download.remote (or top-level remote) for rclone source")

        src_path = self.param("download", "src_path")
        scene = self._scene
        flags = self.param("download", "flags", default=[])
        split = self.param("download", "split", default=None)
        base = src_path.rstrip("/")
        full_path = f"{base}/{split}/{scene}"

        # AV2SensorDataLoader expects ``data_root/<log_id>/`` (not a flat raw tree).
        scene_dest = self.config.raw_dir / scene
        scene_dest.mkdir(parents=True, exist_ok=True)

        self.log.info(f"Scene  : {scene}")
        self.log.info(f"Split  : {split}")
        self.log.info(f"Source : {remote}:{full_path}")
        self.log.info(f"Dest   : {scene_dest}")
        self.rclone_copy(remote, full_path, scene_dest, flags)

    def render(self) -> None:
        script = self.param("render", "render_script", default="scripts/run_av2_datagen_render.sh")
        vggt_dir = self._vggt_dir
        if not vggt_dir.is_dir():
            raise FileNotFoundError(f"vggt-omega repo not found: {vggt_dir}")

        scene_dir = self._av2_data_root / self._scene
        if not scene_dir.is_dir():
            raise FileNotFoundError(f"Downloaded scene not found: {scene_dir}")

        render_config = self._write_render_config()

        self.log.info(f"VGGT dir   : {vggt_dir}")
        self.log.info(f"Script     : {script}")
        self.log.info(f"Scene      : {self._scene}")
        self.log.info(f"Data root  : {self._av2_data_root}")
        self.log.info(f"Output dir : {self._render_output_root}")
        self.sh(
            f"bash {script}",
            cwd=vggt_dir,
            env_extra=self._env(render_config),
        )

    def save_pairs(self) -> None:
        """Validate render outputs under ``outputs/render_test/scenes/<log_id>/``."""
        scene_dir = self._scene_output_dir
        expected_dirs = ("rgb", "depth")
        expected_files = ("scene_render.mp4", "comparison.gif")

        missing_dirs = [name for name in expected_dirs if not (scene_dir / name).is_dir()]
        if missing_dirs:
            raise FileNotFoundError(f"Missing output dirs in {scene_dir}: {missing_dirs}")

        missing_files = [name for name in expected_files if not (scene_dir / name).is_file()]
        if missing_files:
            raise FileNotFoundError(f"Missing output files in {scene_dir}: {missing_files}")

        n_rgb = sum(1 for p in (scene_dir / "rgb").glob("*.jpg") if p.is_file())
        n_depth = sum(1 for p in (scene_dir / "depth").glob("*.npz") if p.is_file())
        self.log.info(f"rgb   : {n_rgb} frames in {scene_dir / 'rgb'}")
        self.log.info(f"depth : {n_depth} npz files in {scene_dir / 'depth'}")
        for name in expected_files:
            self.log.info(f"{name}: {scene_dir / name}")

    def cleanup(self) -> None:
        remote = self._cleanup_remote()
        dest_path = self.param("cleanup", "dest_path")
        flags = self.param("cleanup", "flags", default=[])
        delete_local = self.param("cleanup", "delete_after_upload", default=True)
        delete_job_cfg = self.param("cleanup", "delete_job_config", default=False)

        upload_ok = False
        try:
            if not remote or not dest_path:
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
                self._cleanup_local_intermediates()
            if upload_ok:
                self._delete_job_config_yaml(delete_job_cfg)
        self.log.info("cleanup complete")

    def _rclone_cmd_prefix(self) -> list[str]:
        cmd = ["rclone"]
        rclone_conf = self.param("rclone_config")
        if rclone_conf:
            conf_path = Path(rclone_conf).expanduser()
            if not conf_path.is_absolute():
                conf_path = self.config.repo_root / conf_path
            cmd.extend(["--config", str(conf_path)])
        return cmd

    def _rclone_copy(
        self,
        local_src: Path,
        remote: str,
        remote_dest_path: str,
        flags: list[str] | None,
    ) -> None:
        cmd = self._rclone_cmd_prefix()
        cmd.extend(["copy", str(local_src), f"{remote}:{remote_dest_path}"])
        if flags:
            cmd.extend(flags)
        self.sh(cmd)

    def _cleanup_local_intermediates(self) -> None:
        self.log.info("Deleting local intermediates ...")
        for name in ("raw", "rendered", "pairs", "logs", "outputs", "cache"):
            d = self.config.data_root / name
            if d.is_dir():
                self.log.info(f"  rm -rf {d}")
                shutil.rmtree(d, ignore_errors=True)
        cfg = self.config.data_root / "vggt_render_config.yaml"
        if cfg.is_file():
            self.log.info(f"  rm {cfg}")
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
