"""Deterministic headless Blender 4.5 LTS runner for Tier A sculpting & OptiX 4K baking."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any


DEFAULT_BLENDER_CANDIDATES = [
    Path(r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 4.4\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe"),
]


def find_blender() -> Path:
    env_p = os.environ.get("SIMULATURE_BLENDER_EXE")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    for cand in DEFAULT_BLENDER_CANDIDATES:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Blender 4.5 executable not found. Set SIMULATURE_BLENDER_EXE or install Blender 4.5."
    )


def run_blender_script(
    script_path: Path,
    config: dict[str, Any],
    work_dir: Path,
    timeout_s: int = 600,
) -> dict[str, Any]:
    """Run a Blender Python script headlessly with JSON config/result handoff."""
    blender = find_blender()
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = work_dir / f"{script_path.stem}_config.json"
    res_path = work_dir / f"{script_path.stem}_result.json"
    if res_path.exists():
        res_path.unlink()
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    cmd = [
        str(blender),
        "--background",
        "--factory-startup",
        "--python-exit-code", "1",
        "--python", str(script_path),
        "--",
        str(cfg_path),
        str(res_path),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    dt = time.perf_counter() - t0
    if proc.returncode != 0 or not res_path.exists():
        raise RuntimeError(
            f"Blender script {script_path.name} failed (rc={proc.returncode}, {dt:.1f}s)\n"
            f"--- STDOUT ---\n{proc.stdout[-2500:]}\n"
            f"--- STDERR ---\n{proc.stderr[-2500:]}"
        )
    result = json.loads(res_path.read_text(encoding="utf-8"))
    result["wall_s"] = round(dt, 2)
    return result
