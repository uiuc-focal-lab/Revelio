import os
import subprocess
from typing import List, Tuple


from typing import Optional


def _build_cmd(
    scenic_path: str,
    seconds: int,
    seed: Optional[int] = None,
    rpc_port: int = 2000,
    rpc_host: str = "127.0.0.1",
) -> List[str]:
    sim_time = max(1, int(round(seconds)))
    cmd = [
        "scenic",
        scenic_path,
        "--simulate",
        "--model",
        "scenic.simulators.carla.model",
        "--param",
        "render",
        "0",
        "--param",
        "port",
        str(rpc_port),
        "--param",
        "address",
        rpc_host,
        "--time",
        str(sim_time),
        "--2d",
    ]
    if seed is not None:
        cmd.extend(["--seed", str(seed)])
    return cmd


def start_scenic_process(
    scenic_path: str,
    seconds: int,
    seed: Optional[int] = None,
    rpc_port: int = 2000,
    rpc_host: str = "127.0.0.1",
) -> subprocess.Popen:
    env = os.environ.copy()
    env["SDL_AUDIODRIVER"] = "dummy"
    env["SDL_VIDEODRIVER"] = "dummy"
    env["CARLA_PORT"] = str(rpc_port)
    env["CARLA_HOST"] = rpc_host
    cmd = _build_cmd(scenic_path, seconds, seed, rpc_port=rpc_port, rpc_host=rpc_host)
    return subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )


def stop_scenic_process(
    proc: subprocess.Popen, timeout: float = 5.0
) -> Tuple[str, str]:
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
    stdout, stderr = proc.communicate()
    return stdout or "", stderr or ""


def run_scenic_once(
    scenic_path: str, rpc_port: int, seconds: int, seed: int
) -> Tuple[bool, str, str]:
    proc = start_scenic_process(scenic_path, seconds, seed, rpc_port=rpc_port)
    try:
        stdout, stderr = proc.communicate(timeout=seconds + 30)
        return proc.returncode == 0, stdout or "", stderr or ""
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        stderr_msg = f"Timed out after {seconds+30}s\n{stderr or ''}"
        return False, stdout or "", stderr_msg
