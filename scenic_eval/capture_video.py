"""In-process video capture for case-study replays.

Call `capture_video(...)` after `spawn_scene_from_scenic(...)` has populated the
world. This function:
  - switches CARLA to async mode
  - attaches a driver-POV RGB camera + collision sensor on the provided ego
  - kicks ego off at 15 mph along its forward vector and applies the model's
    answer control (A=full brake, B=partial brake, C=continue throttle)
  - writes each frame as PNG to `out_dir/` and metadata to `out_dir/capture_meta.json`
  - returns a dict summarising what happened (frames saved, collision info, etc.)

No subprocess, no Scenic tick loop, no handoff between clients — the caller's
CARLA client owns the actors and this function attaches its own sensors to them.
"""
from __future__ import annotations

import json
import pathlib
import queue
import time
from typing import Dict, Optional

import carla
import numpy as np
from PIL import Image


_CONTROLS = {
    "A": dict(throttle=0.0, brake=1.0),
    "B": dict(throttle=0.0, brake=0.4),
    "C": dict(throttle=0.3, brake=0.0),
}


def _driver_camera_transform() -> carla.Transform:
    return carla.Transform(
        carla.Location(x=1.5, z=1.4),
        carla.Rotation(pitch=0.0, yaw=0.0, roll=0.0),
    )


def capture_video(
    world: carla.World,
    ego: carla.Actor,
    out_dir: str,
    answer_letter: str,
    *,
    target_frames: int = 120,
    max_wall_s: float = 150.0,
    sensor_warmup_frames: int = 10,
    initial_speed_mps: float = 6.7,
    camera_w: int = 1920,
    camera_h: int = 1080,
    camera_fov: float = 120.0,
    sensor_tick_s: float = 0.05,
    log=print,
) -> Dict:
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    answer = answer_letter.upper()
    if answer not in _CONTROLS:
        raise ValueError(f"bad answer letter: {answer}")
    ctl_spec = _CONTROLS[answer]
    ctl = carla.VehicleControl(throttle=ctl_spec["throttle"], brake=ctl_spec["brake"])

    # Switch to async so CARLA sim runs at GPU rate instead of waiting on ticks.
    settings = world.get_settings()
    was_sync = settings.synchronous_mode
    if was_sync:
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        log("switched CARLA to async mode")

    try:
        ego.set_simulate_physics(True)
    except Exception as e:
        log(f"set_simulate_physics failed: {e}")

    try:
        ego.set_autopilot(False)
    except Exception as e:
        log(f"set_autopilot(False) failed: {e}")

    # Pin ego stationary until the capture loop runs so nothing drifts during sensor setup.
    try:
        ego.set_target_velocity(carla.Vector3D(0, 0, 0))
        ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
    except Exception as e:
        log(f"pin control failed: {e}")

    # Attach camera + collision sensor.
    bp_lib = world.get_blueprint_library()
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(camera_w))
    cam_bp.set_attribute("image_size_y", str(camera_h))
    cam_bp.set_attribute("fov", str(camera_fov))
    cam_bp.set_attribute("sensor_tick", str(sensor_tick_s))
    cam = world.spawn_actor(cam_bp, _driver_camera_transform(), attach_to=ego)

    col_bp = bp_lib.find("sensor.other.collision")
    col = world.spawn_actor(col_bp, carla.Transform(), attach_to=ego)

    frame_q: "queue.Queue" = queue.Queue()
    collision_q: "queue.Queue" = queue.Queue()

    cam.listen(lambda img: frame_q.put(img) if img is not None else None)
    col.listen(lambda ev: collision_q.put(ev))

    # Record the forward direction (after Scenic spawn) for velocity & pose queries.
    fwd = ego.get_transform().get_forward_vector()

    t_start = time.time()
    frames_seen = 0
    saved = 0
    collision_event = None
    collision_stop_after: Optional[int] = None
    velocity_log = []

    try:
        # Brief settle so the pin registers before the sensor fires its first frame.
        time.sleep(0.2)

        while saved < target_frames and (time.time() - t_start) < max_wall_s:
            try:
                img = frame_q.get(timeout=20)
            except queue.Empty:
                log(f"camera frame timeout (saved={saved})")
                break

            frames_seen += 1
            if frames_seen <= sensor_warmup_frames:
                continue

            arr = np.frombuffer(img.raw_data, dtype=np.uint8)
            arr = arr.reshape((img.height, img.width, 4))
            rgb = arr[:, :, :3][:, :, ::-1].copy()
            Image.fromarray(rgb, mode="RGB").save(out_path / f"frame_{saved:05d}.png", format="PNG")

            try:
                v = ego.get_velocity()
                speed = (v.x * v.x + v.y * v.y + v.z * v.z) ** 0.5
                velocity_log.append(round(speed, 2))
            except Exception:
                speed = None

            if saved == 0:
                try:
                    ego.set_target_velocity(carla.Vector3D(fwd.x * initial_speed_mps, fwd.y * initial_speed_mps, 0.0))
                    ego.apply_control(ctl)
                    log(f"frame 0: initial v={initial_speed_mps} m/s, applied answer={answer} (brake={ctl.brake}, throttle={ctl.throttle})")
                except Exception as e:
                    log(f"kickoff failed: {e}")
            else:
                try:
                    ego.apply_control(ctl)
                    if answer == "C" and speed is not None and speed < initial_speed_mps - 0.2:
                        ego.set_target_velocity(carla.Vector3D(fwd.x * initial_speed_mps, fwd.y * initial_speed_mps, 0.0))
                except Exception as e:
                    log(f"apply_control error: {e}")

            if saved % 10 == 0:
                log(f"frame {saved}: speed={speed if speed is not None else '?'} m/s")

            saved += 1

            if collision_event is None and not collision_q.empty():
                ev = collision_q.get()
                collision_event = {
                    "frame_idx": saved,
                    "wall_time_s": round(time.time() - t_start, 3),
                    "other_actor_type": getattr(ev.other_actor, "type_id", "unknown"),
                    "ego_speed_at_impact": velocity_log[-1] if velocity_log else None,
                }
                log(f"COLLISION: frame={saved} speed={velocity_log[-1] if velocity_log else '?'} other={collision_event['other_actor_type']}")
                collision_stop_after = saved + 20

            if collision_stop_after is not None and saved >= collision_stop_after:
                break
    finally:
        # Tear down our sensors. Ego persists for the caller to destroy.
        for s in (cam, col):
            try:
                s.stop()
                s.destroy()
            except Exception as e:
                log(f"sensor cleanup error: {e}")

    meta = {
        "answer_letter": answer,
        "brake": ctl.brake,
        "throttle": ctl.throttle,
        "total_frames_saved": saved,
        "frames_seen_total": frames_seen,
        "target_frames": target_frames,
        "sensor_warmup_frames": sensor_warmup_frames,
        "initial_velocity_mps": initial_speed_mps,
        "elapsed_wall_s": round(time.time() - t_start, 2),
        "max_wall_s": max_wall_s,
        "collision": collision_event,
        "ego_speed_per_frame": velocity_log,
    }
    (out_path / "capture_meta.json").write_text(json.dumps(meta, indent=2))
    return meta
