#!/usr/bin/env python3
"""Verify CARLA prop blueprints exist across configured towns.

Connects to a running CARLA instance, loads each town, and checks that the
blueprints referenced by our Scenic concepts are available in the blueprint
library. Prints a simple status table per town.
"""

import argparse
import sys
from typing import Iterable

try:
    import carla
except ImportError as exc:  # pragma: no cover - requires CARLA Python API
    raise SystemExit(
        "Failed to import CARLA Python API. Ensure CARLA_HOME/PythonAPI is on PYTHONPATH."
    ) from exc


PROP_BLUEPRINTS = [
    "static.prop.constructioncone",
    "static.prop.trafficcone01",
    "static.prop.trafficcone02",
    "static.prop.container",
    "static.prop.streetbarrier",
    "static.prop.trafficwarning",
    "static.prop.warningconstruction",
    "static.prop.warningaccident",
    "static.prop.chainbarrier",
    "static.prop.busstop",
    "static.prop.trashcan01",
    "static.prop.dirtdebris01",
]


DEFAULT_TOWNS = [
    "Town01",
    "Town02",
    "Town03",
    "Town04",
    "Town05",
    "Town10HD",
]


def check_blueprints(world: carla.World, blueprints):
    library = world.get_blueprint_library()
    results: dict[str, bool] = {}
    for bp_id in blueprints:
        try:
            library.find(bp_id)
            results[bp_id] = True
        except (RuntimeError, IndexError):
            results[bp_id] = False
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Check CARLA prop blueprints across towns")
    parser.add_argument("--host", default="127.0.0.1", help="CARLA host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=2000, help="CARLA port (default: 2000)")
    parser.add_argument(
        "--town",
        action="append",
        dest="towns",
        help="Specific town(s) to check (can be repeated). Defaults to common towns.",
    )
    parser.add_argument(
        "--blueprint",
        action="append",
        dest="blueprints",
        help="Additional blueprint id(s) to verify (can be repeated).",
    )
    args = parser.parse_args()

    towns = args.towns if args.towns else DEFAULT_TOWNS
    blueprints = list(PROP_BLUEPRINTS)
    if args.blueprints:
        blueprints.extend(args.blueprints)

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)

    for town in towns:
        try:
            world = client.load_world(town)
        except RuntimeError as exc:
            print(f"\n=== {town} ===")
            print(f"Failed to load town: {exc}")
            continue

        print(f"\n=== {town} ===")
        results = check_blueprints(world, blueprints)
        max_len = max(len(bp) for bp in results)
        for bp_id in sorted(results):
            status = "OK" if results[bp_id] else "MISSING"
            print(f"{bp_id.ljust(max_len)} : {status}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
