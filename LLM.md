# Scenic → CARLA + LLaVA Evaluation Platform

This document is the single source of truth for the current codebase. It explains the
architecture, setup, data flow, debugging workflow, and the higher-level Scenic scene
composition system so another engineer can take over immediately.

---

## 1. High-Level Overview

We orchestrate Scenic scenarios inside CARLA and score screenshots with a Vision-Language
Model (VLM). Everything runs headlessly on GPU-equipped servers.

Pipeline for one `/run_scenic_eval` request:

1. **Scenic worker** (background process) ensures the CARLA docker is running, then executes
   the provided Scenic script for multiple seeds until it captures `num_examples` frames.
2. For each successful attempt it records:
   - `tmp_frames_attempt_##/ego_XXXXXX.png` and `ego_XXXXXX.npy` (raw RGB array).
   - Once the PNG size stabilises, a copy is stored at `runs/<run_id>/frame_##_seed_XXXXXX.png`
     with the matching `.npy` for debugging.
   - Scenic stdout/stderr is appended to `scenic.log`; the capture helper writes to `capture.log`.
3. **VLM worker** primes `google/gemma-3-27b-it` by default (BF16 when on CUDA) and handles
   inference per frame. You can still point it at other supported families (LLaVA, Phi-3 Vision),
   but Gemma 3 is the tuned path we share.
4. The main FastAPI app aggregates results, logs each prompt/response into `vlm.log`, and returns
   accuracy, per-seed metadata, file paths, and logs.

Outputs are all rooted under `runs/<scenario>_<timestamp>/`.

---

## 2. Code Layout

```
.
├── scenic_eval/               # FastAPI service, workers, CARLA/VLM helpers
│   ├── server.py              # Orchestrator (queues Scenic & VLM workers, aggregates results)
│   ├── scenic_worker.py       # Scenic/CARLA runner, frame capture, retry logic
│   ├── vlm_worker.py          # VLM inference worker
│   ├── vlm_service.py         # Standalone VLM inference HTTP service
│   ├── scenic_runner.py       # Spawns Scenic subprocess with env vars
│   ├── carla_manager.py       # Docker lifecycle helpers (start/stop, GPU selection)
│   ├── capture_ego.py         # Attaches ego camera, saves PNG + NPY per frame
│   ├── vlm.py                 # Minimal VLM manager
│   └── utils.py               # Timestamp helpers, response matcher utilities
├── scenic_builder/            # Scene composition / beam search toolkit
│   ├── beam_search.py         # Greedy-constraint beam search explorer
│   ├── concepts.py            # Lane closures, signage, town presets, VRUs, prop catalog
│   ├── demo.py                # Deterministic scenario builder & CLI harness
│   ├── rules.py               # MCQ rule definitions keyed by concept tags
│   ├── service_client.py      # Thin wrapper around /run_scenic_eval
│   └── unified_scene_system.py # Scene IR, linter, emitters, provenance plumbing
├── start_services.sh          # Convenience launcher for VLM + Scenic eval servers
└── runs/                      # Per-request artifacts
```

### Scenic Builder Highlights

- Concepts build a **Scene IR** (entities + relations) via a simple builder API.
- Linter validates anchors/relations before emission.
- Rule engine matches symbolic predicates (e.g., ahead_of, near) to populate prompt context.
- ScenicEmitter produces `.scenic` scripts (ego car defaults to `vehicle.lincoln.mkz_2017`).
- Beam search (`run_gcd_beam_search`) composes concepts and now hands prompts/expected answers to
  the service.

This higher-level system is documented in more detail at the end (Section 5).

---

## 3. Setup & Quick Start

### 3.1 Environment

```bash
conda create -n sceniccarla python=3.8 -y
conda activate sceniccarla

pip install -r requirements.txt
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision

# Install CARLA client matching your server version
pip install ./carla-0.9.12-cp38-....whl    # or: pip install carla==0.9.16

pip install scenic
```

### 3.2 Run the service

```bash
export HF_HOME=/path/to/huggingface/cache   # optional but recommended for offline use
./start_services.sh                         # launches VLM + Scenic eval servers
```

The helper script boots the VLM service on `${VLM_HOST:-127.0.0.1}:${VLM_PORT:-38201}` and the Scenic
evaluation FastAPI on `${SERVER_HOST:-0.0.0.0}:${SERVER_PORT:-18123}`. To launch manually you can run:

```bash
python -m uvicorn scenic_eval.vlm_service:app --host 127.0.0.1 --port 38201
uvicorn scenic_eval.server:app --host 0.0.0.0 --port 18123
```

Make sure your user can run `docker` without sudo, or adjust `scenic_eval/carla_manager.py` to prefix
`sudo`.

### 3.3 Example request (LLaVA on GPU 1, CARLA on GPU 0)

```bash
curl -X POST http://localhost:18123/run_scenic_eval \
  -H "Content-Type: application/json" \
  -d '{
    "scenic_path": "example.scenic",
    "use_frame_num": 1,
    "prompt": "Is there a vehicle ahead?",
    "expected_answer": "yes",
    "evaluation_method": "answer-in-response",
    "llm_name": "hf:google/gemma-3-27b-it",
    "num_examples": 5,
    "scenic_time_seconds": 20,
    "carla_image": "carlasim/carla:0.9.12",
    "carla_name": "carla-sim",
    "carla_rpc_port": 2000,
    "carla_gpu_device": 0,
    "vlm_cuda_device": 1,
    "output_root": "runs"
  }'
```

Set `evaluation_method` to `mcq` when you supply labelled answer options in the prompt. The
service falls back to case-insensitive substring matching for unknown methods, letting curated
prompts simulate multiple choice without additional schema changes.

**Response fields**

```json
{
  "accuracy": 0.8,
  "correct": 4,
  "total": 5,
  "seeds": [12345, ...],
  "kept_frames": ["runs/example_.../frame_01_seed_12345.png", ...],
  "model_used": "google/gemma-3-27b-it",
  "details": [
    {
      "seed": 12345,
      "status": "ok",
      "scenic_ok": true,
      "kept_frame": ".../frame_01_seed_12345.png",
      "model": "google/gemma-3-27b-it",
      "device": "cuda:1",
      "response_contains_expected": true,
      "evaluation_method": "answer-in-response",
      "raw_response": "Yes, ...",
      "logs": { "scenic": ".../scenic.log", "capture": ".../capture.log" },
      "scenic_stdout": "...",
      "scenic_stderr": "...",
      "attempt": 1
    }
  ]
}
```

`accuracy` becomes `null` when Scenic cannot form a scene; those runs surface extra logs under `non_formable/` so they can be reviewed without skewing scores.

Set `num_examples` to the number of successful frames you want to capture per Scenic script. The worker keeps sampling seeds until it reaches that count (or exhausts retries), so increasing it from the default `1` lets you gather multiple images/inferences in a single request.

---

## 4. Logs & Artifacts

Directory layout for each request (e.g., `runs/beam_otq7lzue_20251009-091121/`):

- `scenario.scenic` – copy of the scenario executed.
- `frame_##_seed_XXXXXX.png` – final frames (stable, after size check).
- `frame_##_seed_XXXXXX.npy` – raw RGB arrays, useful for pixel-forensic debugging.
- `scenic.log` – Scenic stdout/stderr with per-attempt headers.
- `capture.log` – capture helper output (`np` dumps, min/max, etc.).
- `vlm.log` – one entry per inference (`OK ...` lines include prompt + response; `ERROR ...` lines
  include prompt + exception message). Successful entries record the evaluation method that was
  applied and whether the matcher passed.
- `tmp_frames_attempt_##/` – per-attempt raw frames retained for audit.
- `carla.log` – last 400 lines of CARLA docker logs captured at the end of the run.
- `non_formable/` – created only when no frames were captured; includes `scenario.scenic` plus Scenic stdout/stderr for each failing attempt.

These logs make it trivial to replay any failing seed or inspect the exact pixels the model saw.

---

## 5. Scenic Builder & Concept System

This section is the unified reference for the higher-level scene composition stack. It subsumes what
used to live in `scenic_builder/LLM1.md`.

### 5.1 TL;DR

* Users pick **Concepts** (`RainyDusk`, `StopSignAhead`, etc.).
* Concepts emit semantic edits to an intermediate **Scene IR**.
* A **Linter** catches structural mistakes before we ever touch Scenic.
* A **Rule Engine** attaches QA metadata (questions, expected answers).
* **Emitters** lower the same IR to Scenic programs and prompt text.
* Optional **beam search** composes concepts automatically to find interesting scenes.
* The catalog now covers lane closures, construction/accident signage, bus stops, chain barriers, debris patches, full
  CARLA weather presets, Town01 through Town05/Town10HD map presets, and vulnerable road users (cyclists, children, wheelchair
  users, police) with closer default placements. Weather and town concepts now materialise lightweight config entities
  so beam modify/remove actions can overwrite them while emitters translate the attributes into Scenic headers.

### 5.2 Why it exists

* Maintain one declarative blueprint that can fan out to multiple backends (CARLA Scenic, prompt
  text, future engines).
* Work at the level of symbolic relations instead of hand-writing Scenic code.
* Keep everything explainable via provenance, lint diagnostics, and rule matches.

### 5.3 High-Level Architecture

```
Concepts ──► Modifiers ──► Scene IR ──► Linter ──► (optional) Rule Engine ──► Emitters ──► Artifact
                                             │                                     │
                                             └──────────── diagnostics ────────────┘
```

### 5.4 Concepts

* Self-contained building blocks with parameters, preconditions, and optional prompt snippets.
* Typical properties: `id`, `version`, `docs`, `tags`, `params` (e.g., `Range`, booleans).
* `preconditions(ir)` performs symbolic checks against the current IR.
* `instantiate(ir, builder)` produces **Modifiers** (new entities, relations, constraints).
* `slot` strings enforce mutual exclusion (one weather, one traffic light state, etc.).

### 5.5 Scene IR

* **Entity**: `{id, class, attrs, tags, blueprint?, pos?: RelSpec, heading?: HeadingSpec, provenance}`.
* **RelSpec**: anchor + operator + frame + params. Supported ops include `ahead_of`, `left_of`,
  `right_of`, `offset_along`, `offset_by`, `in_region`, and `between` (textual in Scenic).
* **HeadingSpec**: `facing_road`, `facing_anchor(<name>)`, or `relative_deg(float)`.
* **Regions**: named areas used for rules today; Scenic emission is TODO.
* **Constraints**: `hard/soft` plus AST nodes (`BetweenInclusive`, `Distance`, etc.).
* **Behavior**: placeholder for temporal semantics when we need them.
* Provenance is attached everywhere (`created_by`, `modified_by`) for traceability.

### 5.6 Builder API

* `new_entity(cls, token=..., blueprint=..., attrs=..., tags=...) -> Handle`.
* `set_rel(handle, RelSpec(...), heading=HeadingSpec(...))`.
* `add_constraint(ast_expr, strength='hard')`.
* Handles are temporary tokens so concepts can reference entities before final ids are assigned.

### 5.7 Linter

* Structural checks: missing anchors, self-anchors, anchor cycles, one relation per entity.
* Semantic envelope: range validation, positive distances, known region names, per-entity `require`
  budgets to keep Scenic tractable.
* Output includes entity ids, offending operator/params, and provenance for fast debugging.

### 5.8 Rule Engine

* Symbolic geometry (ego-centric x/y heuristics) that powers QA and coverage scoring.
* Rules declare preconditions (`find_entity`, `is_ahead_of`, etc.), question templates, and expected
  answers.
* Beam search uses the highest priority matched rule to pick the prompt fed to evaluation.

### 5.9 Emitters

* **ScenicEmitter**
  * Emits Scenic code with capability-aware degradation (e.g., downgrade `offset_along` when
    `roadDirection` is unavailable).
  * Reads `TownConfig` entities (spawned by `TownPreset`) to update `param map` / `carla_map` headers (fallbacks to Town05 when absent).
  * Converts `WeatherConfig` attributes (`preset`, `weather`, `time_of_day`) into `param weather = ...` headers with `ego` attributes as a legacy fallback.
  * Interprets `traffic-light` concepts by sampling intersections (`inter`, `startLane`, `spot`), forcing Scenic behaviors (`ForceRedLight` / `ForceGreenLight`), and emitting the required distance constraints stored on the `ego` entity.
  * Interprets entity `spawn_location` hints (e.g., lane vs sidewalk) to assign appropriate `regionContainedIn` targets when emitting pedestrians.
  * Injects provenance comments so we can map Scenic lines back to concepts.
* **PromptEmitter**
  * Produces human-readable descriptions mirroring the Scenic output.

### 5.10 Beam Search & Catalog

* `run_gcd_beam_search` composes concepts subject to slot rules and lint success.
* Integrates with the evaluation service via `scenic_builder/service_client.py` to score each candidate scene; evaluation errors or non-formable runs are pruned.
* Search stops after exploring `max_depth` layers (or when no new candidates remain). If the service produced accuracies, the state with the lowest value is returned; otherwise the internal heuristic score (rules matched + entity richness) decides the winner.
* Concept memory can bias search toward historically useful choices.
* Default scheduling explores up to 3/5/7/9/… exploit candidates per depth (capped at 20) while sampling 16/14/12/… explore candidates, giving broad coverage early before tapering.
* When an eval service is configured, beam logs include the temporary Scenic file path used for each evaluated scene so you can jump straight to the backend run artifacts.
* Catalog entries are `ConceptTemplate` instances (`key` + factory). Each selection spawns a fresh concept, enabling modify/remove actions and respect for per-instance capacity checks.

### 5.11 Extending Emitters

Because emitters are just different projections of the Scene IR, adding a new backend (e.g., a Matplotlib plotter or an image-generation prompt) only requires:

1. Implementing the emitter alongside `ScenicEmitter` / `PromptEmitter` in `scenic_builder/unified_scene_system.py`.
2. Instantiating a `CompositionEngine` with that emitter wherever you need the artifact (demo tooling, beam search, service, etc.).
3. Optionally extending beam search or the evaluation server to log/return the new artifact.

### 5.12 Scenic Eval Service Integration

* `scenic_builder/service_client.py` provides `ScenicEvalConfig` plus a `call_scenic_eval` helper.
* `python -m scenic_builder.demo --eval-endpoint http://...` emits curated scenarios (including the emergency-shoulder MCQ), runs a GCD beam-search example, and optionally calls the eval service.
* Pass `--no-beam` to skip beam search or tweak `--beam-width` / `--beam-depth` to explore different search budgets.
* Beam-search callers treat `accuracy = None` as a non-formable scene and prune the branch.

### 5.12 Adding a Concept

1. Create a `Concept` subclass with a unique `slot` when necessary.
2. Keep placement ego-relative when possible (`ahead_of`, `right_of`).
3. Use the builder API to create entities, relations, and constraints.
4. Add or extend rules if the concept changes QA coverage.
5. Register the concept in the catalog or targeted recipes.

### 5.13 Conventions & Style

* Stick to canonical classes (`Car`, `Pedestrian`, `StopSign`, `Prop`); ScenicEmitter maps
  pseudo-classes like `TrafficSignalRed` appropriately.
* Prefer relative placement ops over absolute coordinates.
* Weather: use `WeatherPreset` / `WeatherTime` so a `WeatherConfig` entity is available; `ego` attrs remain fallback-only.
* Counts: inherit `CountBoundMixin` and call `has_capacity(..., param="max_instances")` (or concept-specific `max_*`) so limits are optional and data-driven.
* Spawn placement: set `spawn_location` (e.g., `lane`, `sidewalk`) on entities so emitters and rules can distinguish on-road vs off-road vulnerable users; helper concepts like `PedestrianAheadOffRoad` wrap this.
* Traffic lights: `TrafficLightRedAtIntersection` / `TrafficLightGreenAtIntersection` reposition the ego on an intersection approach, annotate the desired signal state, and let the Scenic emitter synthesize the `Uniform(*network.intersections)` scaffolding plus `ForceRedLight/ForceGreenLight` behaviors.
* Distance bands: near variants stick to `Range(1, 7)` while far variants use `Range(20, 30)` unless a scenario demands otherwise.
* Leverage `slot` strings for mutual exclusion.
* Always set provenance ids when instantiating concepts.

### 5.14 Limitations & Near-Term Roadmap

* No numeric solver upstream; Scenic handles geometry.
* Regions currently emit as comments; needs Scenic support work.
* `between` prints as comments because Scenic lacks a generic operator.
* `facing_road` drops when the backend lacks `roadDirection` capability.
* Rule engine is symbolic; rely on Scenic sampling for precise spatial checks.

### 5.15 Debugging Checklist

* Lint failures: look for missing anchors, self-references, range inversions, anchor cycles.
* Scenic syntax: only emit supported constructs (`ahead of`, `right of`, `require`).
* Weather missing: ensure a weather concept ran so a `WeatherConfig` exists (fallback: `ego` attrs).

### 5.16 Mental Model Recap

* The Scene IR is the single source of truth.
* Concepts are reusable semantic edits, not strings of Scenic code.
* Relative placement keeps scenes portable.
* Lint, provenance, and rule matches make the system debuggable and auditable.
* Beam search is optional—curated recipes work just as well when you want full control.

---

## 6. Debugging Workflow

1. **Scenic failures**: look at `scenic.log` + `capture.log`; re-run `scenario.scenic` manually.
2. **VLM failures**: check `vlm.log` (prompt + error) and the matching `.npy` snapshot.
3. **Frame issues**: raw attempt folders (`tmp_frames_attempt_*`) contain every captured PNG/NPY.
4. **Docker issues**: inspect `runs/<run_id>/carla.log` for container errors.

High-signal steps:

```bash
ls runs/<run_id>
cat runs/<run_id>/vlm.log
python - <<'PY'
import numpy as np
arr = np.load('runs/<run_id>/frame_01_seed_12345.npy')
print(arr.shape, arr.min(), arr.max())
PY
```

---

## 7. Suggested Next Tasks

- Add offline-friendly processor support (bundle LLaVA processor locally to avoid HF network hits).
- Spin up multiple VLM worker processes to parallelise scoring.
- Expand Scenic concept catalog with occlusions and complex traffic scenes.
- Add integration tests that run a miniature scenario end-to-end for CI.

---

## 8. Mental Model Recap

* **Scenic IR is the truth** — emitters are different views of the same scene.
* **Concepts + slots** keep scenes modular and conflict-free.
* **Lint + provenance + logs** make debugging straightforward.
* **Workers + queues** decouple Scenic execution from VLM inference for pipelining.

Armed with this document, you should be able to extend the concept system, run beam search, or
modify the evaluation service confidently. Avail yourself of `runs/<timestamp>/` whenever you need
to inspect raw data or model behaviour.
