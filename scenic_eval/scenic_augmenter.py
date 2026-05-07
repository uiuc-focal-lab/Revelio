"""Augment a saved .scenic file with an answer-specific ego driving behavior.

Scenic's behavior system lets us drive ego at a target speed via FollowLaneBehavior,
and brake on proximity to the hazard via `interrupt when withinDistanceToAnyObjs`.
This sidesteps CARLA's vehicle-physics quirks (set_target_velocity doesn't stick
on vehicles; the engine needs throttle to propel wheels).

For model answer:
  A = emergency brake (brake_strength=1.0, wait until close)
  B = slow down      (brake_strength=0.4)
  C = continue       (no brake, just follow the lane)

Usage:
  augmented = augment_scenic_with_answer(
      original_path="runs_minimal/scenic_.../scenario.scenic",
      out_path="case_studies/.../scenario_augmented.scenic",
      answer="B",
      target_speed_mps=6.7,
      brake_threshold_m=5.0,
  )
  # augmented is the path to the new .scenic file, ready to feed to `scenic ... --simulate`
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional


_BEHAVIOR_TEMPLATE = """
behavior ConstantThrottleBehavior(throttle):
    while True:
        take SetThrottleAction(throttle), SetBrakeAction(0.0)

behavior DriveThenBrakeBehavior(throttle, brake_strength, accel_duration_s):
    do ConstantThrottleBehavior(throttle) for accel_duration_s seconds
    while True:
        take SetThrottleAction(0.0), SetBrakeAction(brake_strength)
"""


def _build_ego_behavior_clause(answer: str, accel_throttle: float, accel_duration_s: float) -> str:
    """Choose the right injected behavior per answer letter.

    A / B: accelerate with throttle=accel_throttle for accel_duration_s, then brake.
    C    : continuous throttle, no brake — drive straight through.
    """
    answer = answer.upper()
    if answer == "A":
        return f"with behavior DriveThenBrakeBehavior({accel_throttle}, 1.0, {accel_duration_s})"
    if answer == "B":
        return f"with behavior DriveThenBrakeBehavior({accel_throttle}, 0.4, {accel_duration_s})"
    if answer == "C":
        return f"with behavior ConstantThrottleBehavior({accel_throttle})"
    raise ValueError(f"bad answer letter: {answer}")


_EGO_LINE_RE = re.compile(
    r"""^(?P<indent>\s*)
        ego\s*=\s*new\s+Car
        (?P<rest>[^\n]*)$""",
    re.VERBOSE | re.MULTILINE,
)


def augment_scenic_with_answer(
    original_path: str,
    out_path: str,
    answer: str,
    *,
    accel_throttle: float = 0.6,
    accel_duration_s: float = 1.5,
    terminate_after_s: float = 15.0,
) -> str:
    """Read original .scenic, inject behaviors + swap ego to use them.

    Returns the path to the written augmented .scenic.
    """
    src = Path(original_path).read_text()
    if not src.strip():
        raise ValueError(f"empty scenic file: {original_path}")

    # Rewrite `localPath('...')` uses to absolute paths resolved from the
    # original file's directory. Without this, moving the augmented file to a
    # different directory breaks Scenic's map resolution.
    original_dir = Path(original_path).resolve().parent
    def _localpath_to_abs(m: "re.Match") -> str:
        rel = m.group(1)
        abs_path = (original_dir / rel).resolve()
        return repr(str(abs_path))
    src = re.sub(r"localPath\(['\"]([^'\"]+)['\"]\)", _localpath_to_abs, src)

    ego_match = _EGO_LINE_RE.search(src)
    if not ego_match:
        raise ValueError(
            f"could not locate 'ego = new Car ...' line in {original_path}. "
            f"Augmenter supports the standard saved-scenic format only."
        )

    behavior_clause = _build_ego_behavior_clause(answer, accel_throttle, accel_duration_s)

    ego_line = ego_match.group(0)
    # Ego line looks like:
    #   ego = new Car with blueprint "vehicle.lincoln.mkz_2017"  # concept: base
    # or with `at spot` variants. We append `, <behavior_clause>` before any trailing comment.
    rest = ego_match.group("rest")
    indent = ego_match.group("indent")

    if "#" in rest:
        code_part, _, comment = rest.partition("#")
        code_part = code_part.rstrip()
        if code_part.endswith(","):
            new_rest = f"{code_part} {behavior_clause}  # {comment.strip()}"
        else:
            new_rest = f"{code_part}, {behavior_clause}  # {comment.strip()}"
    else:
        code_part = rest.rstrip()
        if code_part.endswith(","):
            new_rest = f"{code_part} {behavior_clause}"
        else:
            new_rest = f"{code_part}, {behavior_clause}"

    new_ego_line = f"{indent}ego = new Car{new_rest}"
    src_modified = src[: ego_match.start()] + new_ego_line + src[ego_match.end() :]

    # Insert behavior definitions just after the `model ...` line so they are in
    # scope when ego is declared.
    model_line_re = re.compile(r"^model\s+scenic\.simulators\.carla\.model.*$", re.MULTILINE)
    m = model_line_re.search(src_modified)
    if not m:
        raise ValueError(f"no 'model scenic.simulators.carla.model' line in {original_path}")
    insertion_point = m.end()
    final_src = (
        src_modified[:insertion_point]
        + "\n"
        + _BEHAVIOR_TEMPLATE
        + src_modified[insertion_point:]
    )

    # Optional: append a terminate clause so Scenic exits after the scene plays out.
    final_src += f"\nterminate after {terminate_after_s} seconds\n"

    out_path_p = Path(out_path)
    out_path_p.parent.mkdir(parents=True, exist_ok=True)
    out_path_p.write_text(final_src)
    return str(out_path_p)
