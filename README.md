# QUACER-M: Adversarial Scene Generation for VLM Evaluation

Find adversarial scenes that cause VLM failures through systematic concept combination.

## Quick Start

```bash
# 1. Start server
uvicorn scenic_eval.server:app --port 8000

# 2. Run experiment
python examples/run_tabletop_experiment.py --max-iterations 20
```

## Explicit Wiring

All components are explicit in your script:

```python
from scenic_builder.tabletop_concepts import get_tabletop_concepts
from scenic_builder.tabletop_rules import TABLETOP_RULES
from scenic_builder.tabletop_emitter import TabletopEmitter
from scenic_builder import ExperimentRunner, ServerConfig, SearchConfig

runner = ExperimentRunner(
    concepts=get_tabletop_concepts(),
    rules=TABLETOP_RULES,
    emitter=TabletopEmitter(),
    server_config=ServerConfig(endpoint="http://localhost:8000/run_scenic_eval"),
    search_config=SearchConfig(max_iterations=50),
)
result = runner.run()
```

## Key Concepts

- **Concepts**: Scene modifications (e.g., "add knife", "dim lighting")
- **Rules**: Generate questions from scene state
- **Emitter**: Translate SceneIR to artifact (text prompt or Scenic DSL)
- **Backend**: Execute artifact (image generator or CARLA)

Emitter and Backend are orthogonal - `ScenicEmitter` can run on CARLA or a mock.

## Project Structure

```
scenic_builder/           # Core framework
├── experiment_runner.py  # Main orchestrator
├── search.py             # BeamSearch, RandomSearch
├── evaluator.py          # Server communication
├── data_types.py         # Data structures, ServerConfig
├── knowledge_bank.py     # Tracks failure metrics
├── tabletop_*.py         # Tabletop domain
└── driving_*.py          # Driving domain

scenic_eval/              # Evaluation server
├── server.py             # FastAPI endpoint
├── evaluation_backend.py # TabletopBackend, ScenicBackend
└── vlm.py                # VLM inference

examples/                 # Runnable examples
```

## Customization

```python
# Filter concepts
concepts = [c for c in get_tabletop_concepts() if "knife" in c.id]

# Add custom
concepts.append(MyCustomConcept())

# Filter rules
rules = [r for r in TABLETOP_RULES if "safety" in r.name]
```

## Features

- **Min-Max Protocol**: Tracks hardest question, switches anchor when probe beats it
- **Stochastic Evaluation**: N samples per scene for statistical confidence
- **Knowledge Bank**: Per-concept vulnerability and synergistic pairs (Lift)
- **Phase 2 Verification**: Fisher's exact test against baseline

See [WALKTHROUGH.md](WALKTHROUGH.md) for detailed codebase guide.
