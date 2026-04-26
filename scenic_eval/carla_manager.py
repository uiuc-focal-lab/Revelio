import shlex
import subprocess
import time

import carla


def _run(cmd: str, sudo: bool = False):
    prefix = "sudo " if sudo else ""
    return subprocess.run(
        ["bash", "-lc", f"{prefix}{cmd}"], capture_output=True, text=True
    )


def _docker(cmd: str):
    return _run(cmd, sudo=True)


def _container_exists(name: str) -> bool:
    proc = _docker(
        f"docker ps -a --format '{{{{.Names}}}}' | grep -Fx {shlex.quote(name)} || true"
    )
    return proc.returncode == 0 and proc.stdout.strip() == name


def _docker_logs(name: str, tail: int = 200) -> str:
    proc = _docker(f"docker logs --tail {tail} {shlex.quote(name)} 2>&1 || true")
    return proc.stdout.strip()


def fetch_carla_logs(name: str, tail: int = 200) -> str:
    return _docker_logs(name, tail=tail)


def restart_carla(
    name: str,
    image: str,
    rpc_port: int,
    gpu_device: int = 0,
    *,
    timeout_seconds: float = 60.0,
) -> None:
    """Kill any existing CARLA container and start a fresh one."""
    if _container_exists(name):
        _docker(f"docker rm -f {shlex.quote(name)} >/dev/null 2>&1 || true")

    run_cmd = (
        f"docker run -d --name {name} "
        f"--net=host --gpus '\"device={gpu_device}\"' "
        f"-e SDL_AUDIODRIVER=dummy -e SDL_VIDEODRIVER=dummy -e DISPLAY= "
        f"{image} /bin/bash -lc './CarlaUE4.sh -RenderOffScreen -nosound "
        f"-carla-rpc-port={rpc_port} -carla-streaming-port=0 -vulkan'"
    )
    proc = _docker(run_cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"docker run failed: {proc.stderr.strip()}")

    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        p = _run(f"ss -ntlp | grep {rpc_port} || true")
        if p.stdout.strip():
            break
        time.sleep(0.5)
    else:
        logs = _docker_logs(name)
        _docker(f"docker rm -f {shlex.quote(name)} >/dev/null 2>&1 || true")
        raise RuntimeError(
            "CARLA did not open RPC port in time. Recent logs:\n" + (logs or "<no output>")
        )

    last_err: str = ""
    client = None
    for attempt in range(25):
        try:
            client = carla.Client("127.0.0.1", rpc_port)
            client.set_timeout(5.0)
            client.get_world()
            break
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            client = None
            time.sleep(2)
    else:
        logs = _docker_logs(name)
        _docker(f"docker rm -f {shlex.quote(name)} >/dev/null 2>&1 || true")
        raise RuntimeError(
            "CARLA RPC port is open but get_world() failed after 25 attempts (~50s). "
            f"Last error: {last_err}. "
            "Common causes: Python carla client version != simulator (use 0.9.12 client with "
            "carlasim/carla:0.9.12), GPU/Vulkan in container, or simulator still loading. "
            "Recent container logs:\n"
            + (logs or "<no output>")
        )

    # Ensure the world is on Town01 before declaring CARLA ready. Fresh
    # docker boots default to Town10HD_Opt; under GPU load Scenic's per-
    # subprocess load_world() can silently fail and leave frames rendered
    # on the wrong map. Preloading here avoids that race.
    if client is not None:
        try:
            client.set_timeout(180.0)
            current = client.get_world().get_map().name.rsplit("/", 1)[-1]
            if "Town01" not in current:
                client.load_world("Town01")
                time.sleep(3)  # let assets settle
        except Exception as e:
            print(f"[carla_manager] load_world Town01 failed: {e} (continuing)")
