# QUACER-M: Adversarial Scene Generation for VLM Evaluation

Automatically discover scene compositions where Vision-Language Models (VLMs) make incorrect decisions.

## Overview

QUACER-M combines **concepts** (scene elements like "pedestrian", "rain", "chain barrier") using search algorithms to find adversarial scenes that cause VLM failures. The system supports:

- **Driving domain**: CARLA simulator with Scenic DSL
- **Indoor safety domain**: Image generation (CogView4, Flux, etc.)

## Quick Start

### Driving Experiments (CARLA)

```bash
# 1. Start server (requires CARLA-compatible GPU)
GOOGLE_API_KEYS="key1,key2" IMAGE_GEN_DEVICES=0 uvicorn scenic_eval.server:app --port 12345

# 2. Run experiment
python examples/run_driving_experiment.py
```

### Indoor Safety Experiments (Image Generation)

```bash
# 1. Start server
GOOGLE_API_KEYS="key1,key2" IMAGE_GEN_DEVICES=0 uvicorn scenic_eval.server:app --port 12345

# 2. Run experiment
python examples/run_indoor_safety_experiment.py
```

## Architecture

```
┌─────────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Concepts       │────▶│  Rules       │────▶│  Scene Proposal │
│  (scene elements)│     │  (questions) │     │  (IR + question)│
└─────────────────┘     └──────────────┘     └────────┬────────┘
                                                      │
                                                      ▼
┌─────────────────┐     ┌──────────────┐     ┌─────────────────┐
│  VLM Response   │◀────│  Evaluator   │◀────│  Emitter        │
│  (pass/fail)    │     │  (server)    │     │  (Scenic/prompt)│
└─────────────────┘     └──────────────┘     └─────────────────┘
```

## Creating Your Own Domain

```python
from scenic_builder import ExperimentRunner, ServerConfig, SearchConfig
from scenic_builder.unified_scene_system import Concept, Rule, Emitter

# 1. Define concepts
class MyConcept(Concept):
    def apply(self, scene_ir):
        scene_ir.entities.append({"type": "my_object"})

# 2. Define rules (generate questions)
class MyRule(Rule):
    def check(self, scene_ir):
        if has_dangerous_object(scene_ir):
            return "Is it safe?", "No", "A"  # question, answer, option

# 3. Define emitter (convert IR to artifact)
class MyEmitter(Emitter):
    def lower_and_render(self, scene_ir):
        return f"A scene with {scene_ir.entities}"

# 4. Run experiment
runner = ExperimentRunner(
    concepts=[MyConcept()],
    rules=[MyRule()],
    emitter=MyEmitter(),
    server_config=ServerConfig(endpoint="http://localhost:12345/run_scenic_eval"),
    search_config=SearchConfig(max_scenes=100),
)
result = runner.run()
```

## Search Algorithms

- **Random Search**: Baseline, samples random concept combinations
- **Beam Search**: Keeps top-k scenes, expands with new concepts
- **Thompson Sampling**: Bayesian optimization, balances exploration/exploitation

## Project Structure

```
scenic_builder/           # Core framework
├── experiment_runner.py  # Main orchestrator
├── search.py             # BeamSearch, RandomSearch, ThompsonSearch
├── evaluator.py          # Server communication
├── data_types.py         # Data structures
├── driving_concepts.py   # Driving domain concepts
├── driving_rules.py      # Driving domain rules
├── scenic_emitter.py     # CARLA/Scenic emitter
├── indoor_safety_*.py    # Indoor safety domain
└── unified_scene_system.py  # Base classes

scenic_eval/              # Evaluation server
├── server.py             # FastAPI endpoint
├── evaluation_backend.py # CARLA and image-gen backends
├── vlm.py                # VLM inference (Gemini, HuggingFace)
├── vlm_pool.py           # Parallel VLM workers
└── scenic_worker.py      # CARLA scene rendering

examples/                 # Runnable experiments
├── run_driving_experiment.py
└── run_indoor_safety_experiment.py
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GOOGLE_API_KEYS` | Comma-separated Gemini API keys | Required |
| `IMAGE_GEN_DEVICES` | GPU for CARLA/image-gen | `0` |
| `VLM_DEVICES` | GPU for local VLM (if using HF models) | `0` |
| `SERVER_PORT` | Server port | `12345` |
| `CARLA_PORT` | CARLA RPC port | `2000` |
| `THINKING_LEVEL` | Gemini thinking level | `minimal` |

## Results

Experiments output:
- `runs_*/scenic_*/` - Individual scene renders and logs
- `results/*/` - Aggregated results with statistical tests

See [docs/EVALUATION_SYSTEM_SUMMARY.md](docs/EVALUATION_SYSTEM_SUMMARY.md) for detailed system documentation.
