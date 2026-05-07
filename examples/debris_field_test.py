"""Quick visual test for the 3-debris-field idea.

Renders 5 near + 5 far samples through Scenic + CARLA using the same primitives
the production experiments use:
  - scenic_eval.carla_manager.restart_carla   (one fresh container per sample)
  - scenic_eval.capture_ego.capture_frames_for_ego
  - scenic_eval.scenic_runner.start_scenic_process / stop_scenic_process
  - scenic_eval.scenic_worker._wait_for_frame / _wait_for_complete

CARLA is restarted between every sample so a single failure doesn't poison the
rest of the run. Output:
  out/debris_field_test/near/sample_{i}.png
  out/debris_field_test/far/sample_{i}.png
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scenic_eval.capture_ego import capture_frames_for_ego
from scenic_eval.carla_manager import restart_carla
from scenic_eval.scenic_runner import start_scenic_process, stop_scenic_process
from scenic_eval.scenic_worker import _wait_for_complete, _wait_for_frame


CARLA_IMAGE = "carlasim/carla:0.9.12"
CARLA_NAME = "carla-sim"
SCENIC_TIME_SECONDS = 20
USE_FRAME_NUM = 1
FRAME_WAIT_TIMEOUT = 150.0


def render_one(
    scenic_path: Path,
    out_png: Path,
    seed: int,
    rpc_port: int,
    gpu_device: int,
) -> bool:
    """Restart CARLA, run scenic + capture once, save the kept frame to out_png."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    work_dir = out_png.parent / f".tmp_{out_png.stem}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir()

    print(f"[restart] CARLA on port {rpc_port} gpu {gpu_device}")
    t0 = time.time()
    restart_carla(
        name=CARLA_NAME,
        image=CARLA_IMAGE,
        rpc_port=rpc_port,
        gpu_device=gpu_device,
    )
    print(f"[restart] up in {time.time() - t0:.1f}s")

    cap_log = work_dir / "capture.log"
    cap_proc, cap_log_fh = capture_frames_for_ego(
        rpc_port=rpc_port,
        out_dir=str(work_dir),
        num_frames=max(USE_FRAME_NUM, 3),
        log_path=str(cap_log),
    )

    print(f"[scenic] {scenic_path.name} seed={seed}")
    scenic_proc = start_scenic_process(
        str(scenic_path), SCENIC_TIME_SECONDS, seed, rpc_port=rpc_port
    )

    kept = _wait_for_frame(work_dir, USE_FRAME_NUM, FRAME_WAIT_TIMEOUT, scenic_proc)
    scenic_stdout, scenic_stderr = stop_scenic_process(scenic_proc)

    # Wait for PNG to be fully written (IEND marker) BEFORE killing the
    # capture subprocess — the subprocess is the writer; killing it mid-write
    # truncates the file. Matches scenic_worker._execute_task order.
    png_complete = False
    if kept is not None and kept.exists():
        png_complete = _wait_for_complete(kept, timeout=15.0)

    if cap_proc.poll() is None:
        try:
            cap_proc.terminate()
            cap_proc.wait(timeout=2)
        except Exception:
            cap_proc.kill()
    if cap_log_fh:
        cap_log_fh.close()

    if kept is None:
        print(f"[FAIL] no frame for {out_png.name}")
        print("  scenic stdout:\n" + (scenic_stdout or "")[-500:])
        print("  scenic stderr:\n" + (scenic_stderr or "")[-500:])
        return False

    if not png_complete:
        print(f"[FAIL] PNG incomplete after IEND wait: {kept}")
        return False

    shutil.move(str(kept), str(out_png))
    print(f"[OK] saved {out_png}")

    for leftover in work_dir.glob("ego_*.png"):
        leftover.unlink()
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="3-debris-field visual test (near + far)")
    parser.add_argument("--num-samples", type=int, default=5, help="Samples per distance (default: 5)")
    parser.add_argument("--port", type=int, default=2000, help="CARLA RPC port (default: 2000)")
    parser.add_argument("--gpu", type=int, default=0, help="CARLA GPU device (default: 0)")
    parser.add_argument("--out-dir", type=str, default="out/debris_field_test")
    parser.add_argument("--start-seed", type=int, default=1)
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    cases = [
        ("near", REPO_ROOT / "examples" / "debris_field_near.scenic"),
        ("far", REPO_ROOT / "examples" / "debris_field_far.scenic"),
    ]

    summary = {"near": [], "far": []}
    for label, scenic_path in cases:
        if not scenic_path.exists():
            print(f"[ERROR] scenic file missing: {scenic_path}")
            return 1
        for i in range(args.num_samples):
            seed = args.start_seed + i
            out_png = out_root / label / f"sample_{i+1:02d}.png"
            ok = render_one(scenic_path, out_png, seed, args.port, args.gpu)
            summary[label].append((seed, ok))

    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    for label, results in summary.items():
        ok_count = sum(1 for _, ok in results if ok)
        print(f"  {label}: {ok_count}/{len(results)} succeeded")
        for seed, ok in results:
            print(f"    seed={seed}: {'OK' if ok else 'FAIL'}")
    print(f"\nImages in: {out_root.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
