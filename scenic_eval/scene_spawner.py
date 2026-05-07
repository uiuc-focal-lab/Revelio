"""In-process scene spawner for case-study videos.

Reads a .scenic file via Scenic's Python API, generates one scene, loads the
correct CARLA map and weather, and spawns every object via our CARLA client
(not Scenic's subprocess). Actors are owned by the caller's client — they
persist as long as the CARLA Client stays connected.

This replaces the Scenic-subprocess + SIGKILL + find_ego dance we were doing:
one process, one client, full control. No Scenic tick-loop overrides.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import carla
import scenic
from scenic.simulators.carla.utils import utils as scenic_carla_utils


@dataclass
class SpawnedScene:
    world: carla.World
    ego: carla.Actor
    obstacles: List[carla.Actor] = field(default_factory=list)
    traffic_light_overrides: List[carla.TrafficLight] = field(default_factory=list)
    params: Dict = field(default_factory=dict)

    def destroy(self) -> None:
        """Destroy all spawned actors + unfreeze any traffic lights we touched."""
        for tl in self.traffic_light_overrides:
            try:
                tl.freeze(False)
            except Exception:
                pass
        for actor in [self.ego, *self.obstacles]:
            try:
                if actor is not None and actor.is_alive:
                    actor.destroy()
            except Exception:
                pass


_WEATHER_PRESETS = {
    "ClearNoon": carla.WeatherParameters.ClearNoon,
    "CloudyNoon": carla.WeatherParameters.CloudyNoon,
    "WetNoon": carla.WeatherParameters.WetNoon,
    "WetCloudyNoon": carla.WeatherParameters.WetCloudyNoon,
    "MidRainyNoon": carla.WeatherParameters.MidRainyNoon,
    "HardRainNoon": carla.WeatherParameters.HardRainNoon,
    "SoftRainNoon": carla.WeatherParameters.SoftRainNoon,
    "ClearSunset": carla.WeatherParameters.ClearSunset,
    "CloudySunset": carla.WeatherParameters.CloudySunset,
    "WetSunset": carla.WeatherParameters.WetSunset,
    "WetCloudySunset": carla.WeatherParameters.WetCloudySunset,
    "MidRainSunset": carla.WeatherParameters.MidRainSunset,
    "HardRainSunset": carla.WeatherParameters.HardRainSunset,
    "SoftRainSunset": carla.WeatherParameters.SoftRainSunset,
}


def _load_world_if_needed(client: carla.Client, target_map: str) -> carla.World:
    """Load target map only if current map differs (load_world is expensive)."""
    world = client.get_world()
    current = world.get_map().name.rsplit("/", 1)[-1]
    # CARLA map names are like "Town01" or "Carla/Maps/Town01" — normalise.
    if target_map and target_map not in current:
        world = client.load_world(target_map)
        time.sleep(2.0)
    return world


def _spawn_one(
    world: carla.World,
    blueprint_id: str,
    position,  # scenic Vector
    heading_orientation,
) -> Optional[carla.Actor]:
    """Translate Scenic pose → CARLA transform, spawn actor. Returns None if spawn fails."""
    bp_lib = world.get_blueprint_library()
    try:
        bp = bp_lib.find(blueprint_id)
    except IndexError:
        filters = bp_lib.filter(blueprint_id)
        bp = filters[0] if filters else None
    if bp is None:
        print(f"[spawn_scene] no blueprint found for '{blueprint_id}'")
        return None

    loc = scenic_carla_utils.scenicToCarlaLocation(position, world=world, blueprint=blueprint_id, snapToGround=True)
    rot = scenic_carla_utils.scenicToCarlaRotation(heading_orientation)
    transform = carla.Transform(loc, rot)
    try:
        return world.spawn_actor(bp, transform)
    except RuntimeError as e:
        # Often "spawn failed because of collision at spawn position" — nudge up z.
        transform.location.z += 0.5
        try:
            return world.spawn_actor(bp, transform)
        except RuntimeError as e2:
            print(f"[spawn_scene] spawn failed for {blueprint_id} at {transform}: {e2}")
            return None


def spawn_scene_from_scenic(
    scenic_path: str,
    client: carla.Client,
    seed: Optional[int] = None,
    max_iterations: int = 200,
) -> SpawnedScene:
    """Parse .scenic, generate one scene, load the map/weather, spawn every object.

    Returns a SpawnedScene whose .ego and .obstacles are live CARLA actors owned
    by the caller's client. Call .destroy() when done.
    """
    if seed is not None:
        random.seed(seed)

    scenario = scenic.scenarioFromFile(scenic_path, mode2D=True)
    scene, iters = scenario.generate(maxIterations=max_iterations)
    print(f"[spawn_scene] {scenic_path.rsplit('/',1)[-1]}: generated in {iters} iter, {len(scene.objects)} objects")

    # Load the map if needed.
    target_map = scene.params.get("carla_map")
    world = _load_world_if_needed(client, target_map) if target_map else client.get_world()

    # Set weather.
    weather_name = scene.params.get("weather")
    if weather_name and weather_name in _WEATHER_PRESETS:
        world.set_weather(_WEATHER_PRESETS[weather_name])
        print(f"[spawn_scene] weather: {weather_name}")
    elif weather_name:
        print(f"[spawn_scene] unknown weather preset '{weather_name}' — using default")

    # Spawn each object. The first one is ego by Scenic convention.
    actors: List[carla.Actor] = []
    for i, obj in enumerate(scene.objects):
        bp_id = getattr(obj, "blueprint", None)
        if not bp_id:
            print(f"[spawn_scene] object {i} has no blueprint; skipping")
            continue
        actor = _spawn_one(world, bp_id, obj.position, obj.orientation)
        if actor is not None:
            actors.append(actor)
            print(f"[spawn_scene] spawned {bp_id} as {actor.type_id} (id={actor.id})")

    if not actors:
        raise RuntimeError("spawn_scene: no actors spawned")

    # ego must be a vehicle. If actors[0] failed to spawn (e.g. collision at
    # spawn position) the first surviving actor may be a static prop, which
    # has no apply_control. Pick the first vehicle instead.
    ego = None
    obstacles = []
    for a in actors:
        if ego is None and isinstance(a, carla.Vehicle):
            ego = a
        else:
            obstacles.append(a)
    if ego is None:
        raise RuntimeError(
            "spawn_scene: no Vehicle spawned (ego likely failed at spawn position)"
        )

    return SpawnedScene(
        world=world,
        ego=ego,
        obstacles=obstacles,
        params=dict(scene.params),
    )
