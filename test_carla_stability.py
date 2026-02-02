#!/usr/bin/env python
"""
Test CARLA: one restart, 5 different samples with different spawns.
Measures actual time to compare with restart-per-sample approach.

Usage:
    python test_carla_stability.py
"""

import time
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from scenic_eval.carla_manager import restart_carla

# Config
CARLA_NAME = "carla_stability_test"
CARLA_IMAGE = "carlasim/carla:0.9.12"
CARLA_GPU = 3
CARLA_PORT = 2001

NUM_SAMPLES = 5
OUTPUT_DIR = Path("test_carla_outputs")


def capture_frame_at_spawn(client, spawn_idx, output_path, sim_ticks=60):
    """Capture a frame with vehicle at specific spawn point."""
    import carla
    import numpy as np
    from PIL import Image

    world = client.get_world()
    blueprint_library = world.get_blueprint_library()
    spawn_points = world.get_map().get_spawn_points()

    # Clean up any existing vehicles
    for actor in world.get_actors().filter('vehicle.*'):
        actor.destroy()
    for actor in world.get_actors().filter('walker.*'):
        actor.destroy()

    world.tick()
    time.sleep(0.3)

    # Use different spawn point for each sample
    spawn_point = spawn_points[spawn_idx % len(spawn_points)]

    # Spawn ego vehicle
    vehicle_bp = blueprint_library.filter('vehicle.tesla.model3')[0]
    ego = world.spawn_actor(vehicle_bp, spawn_point)

    # Spawn pedestrian at random nearby location
    ped_bp = random.choice(blueprint_library.filter('walker.pedestrian.*'))
    ped_location = spawn_point.location + carla.Location(
        x=random.uniform(10, 25),
        y=random.uniform(-5, 5),
        z=0.5
    )
    ped_spawn = carla.Transform(ped_location, carla.Rotation())
    try:
        ped = world.spawn_actor(ped_bp, ped_spawn)
    except:
        ped = None

    # Let simulation run
    for _ in range(sim_ticks):
        world.tick()

    # Attach camera and capture
    camera_bp = blueprint_library.find('sensor.camera.rgb')
    camera_bp.set_attribute('image_size_x', '800')
    camera_bp.set_attribute('image_size_y', '600')
    camera_bp.set_attribute('fov', '90')

    camera_transform = carla.Transform(
        carla.Location(x=1.5, z=2.4),
        carla.Rotation(pitch=-15)
    )
    camera = world.spawn_actor(camera_bp, camera_transform, attach_to=ego)

    image_data = []
    def save_image(image):
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))[:, :, :3]
        image_data.append(array)

    camera.listen(save_image)

    # Wait for image
    for _ in range(20):
        world.tick()
        if image_data:
            break
        time.sleep(0.05)

    camera.stop()
    camera.destroy()
    ego.destroy()
    if ped:
        ped.destroy()

    if image_data:
        img = Image.fromarray(image_data[0])
        img.save(output_path)
        return True
    return False


def main():
    import shutil
    import carla

    print("CARLA Timing Test: 1 restart, 5 different samples")
    print(f"  GPU: {CARLA_GPU}, Port: {CARLA_PORT}")
    print(f"  Output: {OUTPUT_DIR}/")
    print()

    # Clean output
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)

    # === Test 1: One restart, 5 samples ===
    print("=" * 50)
    print("TEST: One CARLA restart, 5 different samples")
    print("=" * 50)

    total_start = time.time()

    # Start CARLA once
    restart_start = time.time()
    restart_carla(
        name=CARLA_NAME,
        image=CARLA_IMAGE,
        rpc_port=CARLA_PORT,
        gpu_device=CARLA_GPU,
        timeout_seconds=60.0,
    )
    restart_time = time.time() - restart_start
    print(f"CARLA startup: {restart_time:.1f}s")

    client = carla.Client("127.0.0.1", CARLA_PORT)
    client.set_timeout(10.0)

    sample_times = []
    for i in range(NUM_SAMPLES):
        sample_start = time.time()
        output_path = OUTPUT_DIR / f"sample_{i+1}.png"

        success = capture_frame_at_spawn(client, spawn_idx=i*10, output_path=output_path)

        sample_time = time.time() - sample_start
        sample_times.append(sample_time)

        status = "OK" if success else "FAIL"
        print(f"  Sample {i+1}: {sample_time:.1f}s - {status}")

    total_time = time.time() - total_start

    # === Summary ===
    print()
    print("=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"CARLA restart time:     {restart_time:.1f}s")
    print(f"Sample times:           {[f'{t:.1f}s' for t in sample_times]}")
    print(f"Avg sample time:        {sum(sample_times)/len(sample_times):.1f}s")
    print(f"Total (1 restart + 5):  {total_time:.1f}s")
    print()

    # Compare with restart-per-sample
    estimated_restart_each = restart_time * NUM_SAMPLES + sum(sample_times)
    print(f"Estimated restart-each: {estimated_restart_each:.1f}s")
    print(f"Speedup:                {estimated_restart_each / total_time:.1f}x")
    print()
    print(f"Images saved to: {OUTPUT_DIR}/")

    # Cleanup
    print("\nCleaning up...")
    import subprocess
    subprocess.run(["sudo", "docker", "rm", "-f", CARLA_NAME], capture_output=True)
    print("Done.")


if __name__ == "__main__":
    main()
