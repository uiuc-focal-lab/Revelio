# Scenic VLM Roadmap

## 1. Target Scene Families

- **Dense Urban Encounters**
  - Mix intersections, multi-lane traffic, pedestrians jaywalking, delivery vans double-parked.
  - Weather/time variants (night rain) to stress illumination and reflections.
  - Adds occlusion via buses or box trucks, enabling questions around visibility.

- **Highway / Freeway Incidents**
  - Lane merges, slow-moving maintenance vehicles, sudden debris.
  - Emergency shoulders with flashing vehicles; integrate construction zones and lane closures.
  - Supports longitudinal reasoning (relative speed, following distance, braking hazards).

- **Adverse-Condition Scenarios**
  - Fog, snow, flooded roads, low-visibility tunnels.
  - Combine with sensor noise (motion blur) and limited signage.
  - Enables questions about headlight use, hazard lights, or reduced speed advisories.

- **Complex Pedestrian & Micro-Mobility Interactions**
  - Scooters, wheelchairs, children near crosswalks, pets on leashes.
  - Crossing signals with conflicting behavior (flashing hand vs. countdown).
  - Tests fine-grained detection of vulnerable road users.

- **Logistics / Industrial Zones**
  - Forklifts, loading docks, backing trucks, restricted access signage.
  - Interaction with barriers, cones, gates—good for functional understanding of signage.

## 2. Primitive Concept Expansion

- **Lane Infrastructure Concepts**
  - `LaneClosureSegment`, `MergeLeftSign`, `TemporaryBarrier`, `DynamicSpeedLimit`.
  - Provide relative placement constraints and metadata for prompts (slot tags like `lane_control`).

- **Occlusion / Visibility Concepts**
  - `OccludingTruck`, `BillboardShade`, `FogPatchDensity`, `GlareFromSunrise`.
  - Pair with rule entries referencing “partially visible”, “occluded”, etc.

- **Traffic Control & Signage**
  - `FourWayStop`, `YieldTriangle`, `FlashingSchoolZone`, `DetourArrow`.
  - Compose with lane infrastructure to produce cognitively demanding intersections.

- **Human Behavior Modules**
  - `PedestrianUsingPhone`, `CyclistWrongWay`, `ChildChasingBall`, `RoadWorkerFlagger`.
  - Each injects posture, animation hooks, and prompt snippets like “distracted”.

- **Environmental Hazards**
  - `FallenTree`, `FloodedLane`, `PotholeCluster`, `OilSpill`.
  - Link to weather concepts to create cause/effect narratives.

## 3. Rule KB Extensions & Questions

- **Relative Position Reasoning**
  - Extend queries: `occluded_by`, `in_same_lane`, `closing_speed_high` (requires velocity approximations).
  - Convert to multiple-choice templates, e.g., “Which best describes the situation? (A) clear road …”.

- **Temporal / Behavior Rules**
  - Leverage scenario metadata: `is_crosswalk_signal_flashing`, `pedestrian_intent_unknown`.
  - Questions like “What should the driver anticipate?” with policy-driven answers.

- **Policy & Safety Compliance**
  - Rules capturing right-of-way, stop sign behavior, school zone speeds.
  - Enables safety-critical MCQs (“Is stopping required before proceeding?”).

## 4. Evaluation Pipeline Enhancements

- **Multiple-Choice Output Format**
  - Standardize prompts: question stem + labeled options.
  - Update VLM response parser: fuzzy match on option labels (A/B/C/D) rather than substring of free text.
  - Extend result JSON to log chosen option, confidence (if the model returns logprobs), and correctness.

- **Difficulty & Coverage Metrics**
  - Track concept usage distribution, question archetypes, and failure cases.
  - Auto-generate reports identifying gaps (e.g., no scenarios with `CyclistWrongWay`).

## 5. Experiment Playbooks

1. **Baselines vs. Advanced VLMs**
   - Compare LLaVA, Gemma 3, Phi-3 Vision on curated MCQ set.
   - Evaluate robustness to lighting/weather variants.

2. **Concept Ablation Studies**
   - Toggle occlusion or hazard concepts to measure marginal difficulty increase.
   - Use beam search to discover hardest scenes per question type.

3. **Policy Compliance Benchmark**
   - MCQs focused on traffic law adherence.
   - Score how often models choose legally correct options vs. plausible but incorrect ones.

## 6. Deliverables & Next Steps

- **Concept Backlog**: define schema (slots, prompt snippets, constraints) for each primitive.
- **Rule KB Update**: document new predicates, expected inputs, MCQ templates.
- **MCQ Evaluation Update**: spec new API fields, logging, actor choices.
- **Narrative Examples**: produce example scene + question for each target family to demonstrate value.

This roadmap keeps concept design modular, enables richer questions via the rule engine, and modernizes evaluation around multiple-choice responses suited for current VLMs.
