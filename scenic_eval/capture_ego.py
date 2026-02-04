import os
import subprocess
import sys
from typing import IO, Optional, Tuple

PY_SNIPPET = r"""
import time, pathlib, queue, sys, carla
import numpy as np
from PIL import Image

HOST, PORT = "127.0.0.1", int(sys.argv[1])
OUT_DIR = pathlib.Path(sys.argv[2]); OUT_DIR.mkdir(parents=True, exist_ok=True)
NUM = int(sys.argv[3])

def find_ego(world, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        vs = world.get_actors().filter("vehicle.*")
        for v in vs:
            if getattr(v, "type_id", "") == "vehicle.lincoln.mkz_2017":
                return v
        if vs:
            return vs[0]
        time.sleep(0.05)
    return None

def driver_camera_transform(_: carla.Actor) -> carla.Transform:
    return carla.Transform(
        carla.Location(x=1.5, z=1.4),
        carla.Rotation(pitch=0.0, yaw=0.0, roll=0.0)
    )

client = carla.Client(HOST, PORT); client.set_timeout(10)
world = client.get_world()
ego = find_ego(world)
if not ego:
    print("no ego", file=sys.stderr); sys.exit(3)

bp = world.get_blueprint_library().find("sensor.camera.rgb")
bp.set_attribute("image_size_x","1920"); bp.set_attribute("image_size_y","1080")
bp.set_attribute("fov","120"); bp.set_attribute("sensor_tick","0.1")
cam_transform = driver_camera_transform(ego)
cam = world.spawn_actor(bp, cam_transform, attach_to=ego)

q = queue.Queue()

def _listener(image):
    if image is None:
        return
    q.put(image)

cam.listen(_listener)
saved = 0
try:
    while saved < NUM:
        img = q.get(timeout=60)
        array = np.frombuffer(img.raw_data, dtype=np.uint8)
        array = array.reshape((img.height, img.width, 4))
        rgb_array = array[:, :, :3][:, :, ::-1].copy()
        filepath = OUT_DIR / f"ego_{img.frame:06d}.png"
        Image.fromarray(rgb_array, mode="RGB").save(filepath, format="PNG")
        saved += 1
except Exception as e:
    print("capture error:", e, file=sys.stderr)
finally:
    try:
        cam.stop()
        cam.destroy()
    except Exception as cleanup_err:
        print(f"camera cleanup error: {cleanup_err}", file=sys.stderr)
"""


def capture_frames_for_ego(
    rpc_port: int, out_dir: str, num_frames: int, log_path: Optional[str] = None
) -> Tuple[subprocess.Popen, Optional[IO[str]]]:
    """Capture frames from CARLA ego vehicle camera.

    Args:
        rpc_port: CARLA RPC port
        out_dir: Directory to save frames
        num_frames: Number of frames to capture
        log_path: Optional log file path
    """
    env = os.environ.copy()
    stdout = subprocess.DEVNULL
    stderr = subprocess.DEVNULL
    log_file = None
    if log_path:
        log_file = open(log_path, "a", buffering=1)
        stdout = log_file
        stderr = log_file
    proc = subprocess.Popen(
        [sys.executable, "-c", PY_SNIPPET, str(rpc_port), out_dir, str(num_frames)],
        env=env,
        stdout=stdout,
        stderr=stderr,
    )
    return proc, log_file
