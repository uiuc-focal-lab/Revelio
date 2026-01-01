# Codebase Walkthrough

Guide for understanding the QUACER-M codebase systematically.

## What It Does

Find adversarial scenes that cause VLM failures by:
1. Combining concepts (scene modifications) into scenes
2. Rendering to artifacts (text prompts or Scenic DSL)
3. Executing on backend (image generator or CARLA)
4. Asking VLM questions and tracking failures
5. Searching for worse combinations

## Architecture: Explicit Wiring

Your experiment script is the source of truth. No hidden factories.

```
YOUR SCRIPT
├── concepts = get_tabletop_concepts()   # Search space
├── rules = TABLETOP_RULES               # Question generation
├── emitter = TabletopEmitter()          # SceneIR → artifact
├── server_config = ServerConfig(...)    # Backend config
└── runner = ExperimentRunner(...)
```

**Key separation:**
- **Emitter** = output language (Scenic DSL, text prompt)
- **Backend** = execution engine (CARLA, image generator)

These are orthogonal: `ScenicEmitter` can run on CARLA or a mock.

## Reading Order

### 1. Start with Example
`examples/run_tabletop_experiment.py` (~90 lines) - see how components connect.

### 2. Data Types
`scenic_builder/data_types.py` (~170 lines)

Key types:
- `SceneProposal` - (scene, question) pair
- `ProposalResult` - aggregated result over N samples
- `ServerConfig` - backend configuration with `get_expected_emitter_type()`

### 3. Experiment Runner
`scenic_builder/experiment_runner.py` (~290 lines)

Key methods:
- `__init__` - takes concepts, rules, emitter, server_config
- `_validate()` - checks emitter/backend match, server reachability
- `_run_search()` - Phase 1 loop
- `_run_verification()` - Phase 2 with Fisher's test

### 4. Search
`scenic_builder/search.py` (~620 lines)

Min-Max Protocol:
```python
def update(self, result):
    if best.proposal.question != self.current_anchor_question:
        self.current_anchor_question = best.proposal.question  # Switch anchor
```

### 5. Evaluator
`scenic_builder/evaluator.py` (~180 lines)

Flow: render scene → call server → aggregate results → update knowledge bank

### 6. Knowledge Bank
`scenic_builder/knowledge_bank.py` (~200 lines)

Tracks:
- `atomic_vulnerability[concept]` - per-concept failure rate
- `pairwise_failure[{a,b}]` - for Lift calculation

### 7. Domain Files

**Tabletop:**
- `tabletop_concepts.py` - `get_tabletop_concepts()`
- `tabletop_rules.py` - `TABLETOP_RULES`
- `tabletop_emitter.py` - `TabletopEmitter`

**Driving:**
- `driving_concepts.py`, `driving_rules.py`
- `scenic_emitter.py` - `ScenicEmitter`

### 8. Server
- `scenic_eval/server.py` - FastAPI `/run_scenic_eval`
- `scenic_eval/evaluation_backend.py` - TabletopBackend, ScenicBackend

## Data Flow

```
ExperimentRunner.run()
├── _validate() → ConfigurationError or ServerUnreachableError
├── _initialize() → KnowledgeBank, RuleEngine, Evaluator, Search
└── _run_search()
    └── LOOP:
        ├── search.propose(concepts) → EvalRequest
        ├── evaluator.evaluate(request)
        │   ├── emitter.lower_and_render(ir) → artifact
        │   ├── _call_server(artifact, question)
        │   └── _update_knowledge_bank()
        └── search.update(result) → Min-Max Protocol
```

## Key Files

| File | Lines | Purpose |
|------|-------|---------|
| `data_types.py` | 170 | Data structures, ServerConfig |
| `experiment_runner.py` | 290 | Orchestrator with validation |
| `search.py` | 620 | BeamSearch, RandomSearch |
| `evaluator.py` | 180 | Server communication |
| `knowledge_bank.py` | 200 | Metrics tracking |
| `tabletop_*.py` | ~750 | Tabletop domain |
| `server.py` | 300 | FastAPI server |
| `evaluation_backend.py` | 700 | Backend implementations |

## Customization

```python
# Filter concepts
concepts = [c for c in get_tabletop_concepts() if "knife" in c.id]

# Add custom
concepts.append(MyCustomConcept())

# Filter rules
rules = [r for r in TABLETOP_RULES if "safety" in r.name]
```

## Testing Understanding

1. **Explicit wiring** - All components passed directly, no hidden factories
2. **Emitter vs Backend** - Language (Scenic DSL) vs execution (CARLA)
3. **_validate()** - Checks emitter/backend match, server reachable
4. **Min-Max Protocol** - Track anchor question, switch when probe beats it
