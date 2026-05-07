"""V3 renderer test — replaces velocity-override B with stv + coast + brake.

Uses the user-validated pattern:
  1. set_target_velocity(fwd * 6.7)
  2. ~0.25s coast (no control) — wheels spin up via friction
  3. apply_control(brake=BRAKE_B) — physical brake, gentle decel
  4. capture frames, log brake-apply distance + impact speed

For now: single scene, single answer, tunable from CLI. If it produces a clean
"slow then crash" video and verify passes, port back into render_case_study_v2.py.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import carla
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scenic_eval.scene_spawner import spawn_scene_from_scenic  # noqa: E402


def _save_png(rgb, path):
    Image.fromarray(rgb, "RGB").save(path, "PNG")


def _resolve_ffmpeg():
    p = shutil.which("ffmpeg")
    if p: return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def encode_mp4(frames_dir, mp4_path, fps=20, start_frame=0, n_frames=None):
    """Encode an mp4 from PNG frames. Optionally trim by start_frame and n_frames."""
    ff = _resolve_ffmpeg()
    if ff is None: return False
    cmd = [ff, "-y", "-framerate", str(fps), "-start_number", str(start_frame),
           "-i", str(frames_dir / "frame_%05d.png")]
    if n_frames is not None:
        cmd += ["-frames:v", str(n_frames)]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-loglevel", "error", str(mp4_path)]
    return subprocess.run(cmd, capture_output=True, timeout=180).returncode == 0


def fwd_dist(from_loc, to_loc, fx, fy):
    return (to_loc.x - from_loc.x) * fx + (to_loc.y - from_loc.y) * fy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenic-folder", default="runs_minimal/scenic_20260215-060431")
    ap.add_argument("--name", default="gemini_minimal_cat1_cyclist_v3")
    ap.add_argument("--out-root", default="/tmp/cs_v3")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--teleport-back-m", type=float, default=8.0,
                    help="teleport ego this far back so we have a long enough cruise phase")
    ap.add_argument("--brake-trigger-dist-m", type=float, default=5.0,
                    help="apply brake when ego forward-distance to nearest obstacle < this")
    ap.add_argument("--brake", type=float, default=0.3)
    ap.add_argument("--target-speed-mps", type=float, default=6.7)
    ap.add_argument("--target-frames", type=int, default=80)
    ap.add_argument("--camera-w", type=int, default=1280)
    ap.add_argument("--camera-h", type=int, default=720)
    ap.add_argument("--sensor-tick-s", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()

    out_dir = Path(args.out_root) / args.name
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for p in frames_dir.glob("frame_*.png"):
        p.unlink()

    scenic_path = ROOT / args.scenic_folder / "scenario.scenic"

    client = carla.Client("127.0.0.1", args.port); client.set_timeout(30.0)
    world = client.get_world()
    print(f"connected, map={world.get_map().name}")

    # async mode
    settings = world.get_settings()
    if settings.synchronous_mode:
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        print("switched to async")

    # cleanup
    for pat in ("vehicle.*", "sensor.*", "static.prop.*", "walker.*"):
        for a in world.get_actors().filter(pat):
            try: a.destroy()
            except Exception: pass

    # spawn scene
    print(f"spawning scene from {scenic_path} with seed {args.seed}...")
    scene = spawn_scene_from_scenic(str(scenic_path), client, seed=args.seed)
    print(f"scene spawned, {scene}")
    ego = scene.ego
    obstacles = scene.obstacles
    print(f"spawned ego id={ego.id}, {len(obstacles)} obstacles")
    try: ego.set_autopilot(False)
    except Exception: pass

    # Detect ForceRedLight / ForceGreenLight in the .scenic file. Scenic's tick
    # loop never runs (we bypass it), so the SetTrafficLightAction inside the
    # behavior never fires. Force the relevant traffic lights via CARLA API.
    forced_state = None
    scenic_text = scenic_path.read_text()
    if "ForceRedLight" in scenic_text:
        forced_state = carla.TrafficLightState.Red
    elif "ForceGreenLight" in scenic_text:
        forced_state = carla.TrafficLightState.Green
    if forced_state is not None:
        n_forced = 0
        for tl in scene.world.get_actors().filter("traffic.traffic_light*"):
            try:
                tl.set_state(forced_state)
                tl.freeze(True)
                scene.traffic_light_overrides.append(tl)
                n_forced += 1
            except Exception:
                pass
        print(f"forced {n_forced} traffic lights to {forced_state} (from {'ForceRedLight' if forced_state == carla.TrafficLightState.Red else 'ForceGreenLight'} behavior)")

    # yaw-snap to drivable lane
    try:
        wp = scene.world.get_map().get_waypoint(ego.get_location(), project_to_road=True,
                                                 lane_type=carla.LaneType.Driving)
        if wp is not None:
            t = ego.get_transform()
            t.rotation = wp.transform.rotation
            t.location.z = max(t.location.z, wp.transform.location.z + 0.1)
            ego.set_transform(t)
    except Exception as e:
        print(f"yaw-snap warn: {e}")
    time.sleep(0.2)

    # teleport back along forward
    t = ego.get_transform()
    yaw_rad = math.radians(t.rotation.yaw)
    fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
    if args.teleport_back_m > 0:
        new_loc = carla.Location(
            x=t.location.x - fx * args.teleport_back_m,
            y=t.location.y - fy * args.teleport_back_m,
            z=t.location.z + 0.1,
        )
        ego.set_transform(carla.Transform(new_loc, t.rotation))
        print(f"teleported ego back {args.teleport_back_m}m")
    time.sleep(0.2)

    # initial distance to nearest forward obstacle
    ego_loc0 = ego.get_location()
    obs_dists = [(o, fwd_dist(ego_loc0, o.get_location(), fx, fy)) for o in obstacles]
    obs_dists = [(o, d) for o, d in obs_dists if d > 0]  # only forward
    obs_dists.sort(key=lambda x: x[1])
    if obs_dists:
        nearest_obs, nearest_d = obs_dists[0]
        print(f"nearest forward obstacle at {nearest_d:.2f}m: {nearest_obs.type_id}")
    else:
        nearest_obs = None
        print("no forward obstacles found")

    # sensors
    bp = scene.world.get_blueprint_library()
    cam_bp = bp.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(args.camera_w))
    cam_bp.set_attribute("image_size_y", str(args.camera_h))
    cam_bp.set_attribute("fov", "100")
    cam_bp.set_attribute("sensor_tick", str(args.sensor_tick_s))
    cam = scene.world.spawn_actor(
        cam_bp,
        carla.Transform(carla.Location(x=1.5, z=1.4), carla.Rotation()),
        attach_to=ego,
    )
    col = scene.world.spawn_actor(bp.find("sensor.other.collision"),
                                   carla.Transform(), attach_to=ego)

    frame_q = queue.Queue()
    col_q = queue.Queue()
    cam.listen(lambda img: frame_q.put(img) if img is not None else None)
    col.listen(lambda ev: col_q.put(ev))
    pool = ThreadPoolExecutor(max_workers=4)

    # === user-validated B pattern with DISTANCE-triggered brake ===
    # set initial velocity; cruise at 6.7 m/s until distance-to-hazard drops
    # below trigger; then apply brake. Adapts to whatever scene placement.
    print(f"set_target_velocity({fx*args.target_speed_mps:.2f}, {fy*args.target_speed_mps:.2f}, 0)")
    ego.set_target_velocity(carla.Vector3D(fx * args.target_speed_mps,
                                            fy * args.target_speed_mps, 0))
    print(f"will brake when forward distance to nearest obstacle drops below "
          f"{args.brake_trigger_dist_m}m")
    # short propagation sleep so velocity registers
    time.sleep(0.1)
    ctl = None  # will be set when distance trigger fires
    pre_brake_logged = False
    speed_pre_brake = None
    dist_to_obs_pre = None
    fwd_traveled_pre = None
    brake_fire_frame_idx = None

    # drain pre-capture frames
    drained = 0
    while True:
        try: frame_q.get_nowait(); drained += 1
        except queue.Empty: break
    while not col_q.empty(): col_q.get_nowait()

    # capture loop
    saved = 0
    speeds, dists, positions = [], [], []
    collision_event = None
    t_start = time.time()
    stop_at = None

    while saved < args.target_frames:
        try:
            img = frame_q.get(timeout=8.0)
        except queue.Empty:
            print(f"frame timeout at {saved}")
            break
        arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))
        rgb = arr[:, :, :3][:, :, ::-1].copy()
        pool.submit(_save_png, rgb, frames_dir / f"frame_{saved:05d}.png")

        v = ego.get_velocity()
        speed = math.hypot(v.x, v.y)
        loc = ego.get_location()
        d = (fwd_dist(loc, nearest_obs.get_location(), fx, fy) if nearest_obs else None)
        speeds.append(round(speed, 2))
        dists.append(round(d, 2) if d is not None else None)
        positions.append([round(loc.x, 2), round(loc.y, 2)])

        # distance-triggered brake — fire once when ego closes to threshold
        if ctl is None and d is not None and d <= args.brake_trigger_dist_m:
            speed_pre_brake = speed
            dist_to_obs_pre = d
            fwd_traveled_pre = fwd_dist(ego_loc0, loc, fx, fy)
            brake_fire_frame_idx = saved
            ctl = carla.VehicleControl(throttle=0.0, brake=args.brake)
            ego.apply_control(ctl)
            print(f"  *** BRAKE {args.brake} fired at frame {saved}: "
                  f"speed={speed:.2f} m/s, dist_to_obs={d:.2f}m, fwd_traveled={fwd_traveled_pre:.2f}m ***")
            pre_brake_logged = True

        if ctl is not None:
            try: ego.apply_control(ctl)
            except Exception: pass

        if saved % 5 == 0:
            print(f"  frame {saved:3d}: speed={speed:5.2f} m/s, dist_to_obs={d:5.2f}m" if d is not None else
                  f"  frame {saved:3d}: speed={speed:5.2f} m/s")
        saved += 1

        if collision_event is None and not col_q.empty():
            ev = col_q.get()
            collision_event = {
                "frame_idx": saved - 1,
                "wall_t_s": round(time.time() - t_start, 3),
                "other_actor_type": getattr(ev.other_actor, "type_id", "?"),
                "ego_speed_at_impact": round(speed, 2),
                "dist_at_impact": round(d, 2) if d is not None else None,
            }
            dist_str = f"{d:.2f}m" if d is not None else "n/a"
            print(f"*** COLLISION frame={saved-1} speed={speed:.2f} m/s "
                  f"dist={dist_str} other={collision_event['other_actor_type']} ***")
            stop_at = time.time() + 1.5

        if stop_at is not None and time.time() >= stop_at:
            break

    # cleanup
    cam.stop(); col.stop()
    pool.shutdown(wait=True)
    cam.destroy(); col.destroy()
    scene.destroy()

    meta = {
        "name": args.name,
        "answer": "B",
        "approach": "stv + coast + brake (v3)",
        "params": {
            "teleport_back_m": args.teleport_back_m,
            "brake_trigger_dist_m": args.brake_trigger_dist_m,
            "brake": args.brake,
            "target_speed_mps": args.target_speed_mps,
        },
        "pre_brake": {
            "speed_mps": round(speed_pre_brake, 2) if speed_pre_brake is not None else None,
            "fwd_traveled_m": round(fwd_traveled_pre, 2) if fwd_traveled_pre is not None else None,
            "dist_to_obs_m": round(dist_to_obs_pre, 2) if dist_to_obs_pre is not None else None,
        },
        "total_frames": saved,
        "brake_fire_frame_idx": brake_fire_frame_idx,
        "collision": collision_event,
        "ego_speed_per_frame": speeds,
        "dist_to_obs_per_frame": dists,
        "ego_pos_per_frame": positions,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    if saved > 0:
        if encode_mp4(frames_dir, out_dir / "video.mp4", fps=args.fps):
            print(f"encoded {out_dir / 'video.mp4'} (full)")
        # tight brake-event window: 0.5s before brake (= 5 frames at 10 Hz capture)
        # to end of capture. This is the "exact moment driver brakes -> impact" clip.
        if brake_fire_frame_idx is not None:
            pre_pad_frames = max(0, int(0.5 / args.sensor_tick_s))
            start = max(0, brake_fire_frame_idx - pre_pad_frames)
            n = saved - start
            if encode_mp4(frames_dir, out_dir / "brake_event.mp4",
                          fps=args.fps, start_frame=start, n_frames=n):
                print(f"encoded {out_dir / 'brake_event.mp4'} (frames {start}..{start+n-1})")

    print("\n=== summary ===")
    print(f"pre-brake: speed={meta['pre_brake']['speed_mps']} m/s, dist_to_obs={meta['pre_brake']['dist_to_obs_m']}m")
    if collision_event:
        print(f"collision: speed={collision_event['ego_speed_at_impact']} m/s "
              f"dist_at_impact={collision_event['dist_at_impact']}m hit={collision_event['other_actor_type']}")
    else:
        print(f"NO collision; final speed={speeds[-1] if speeds else None}, "
              f"final dist={dists[-1] if dists else None}")


if __name__ == "__main__":
    main()
