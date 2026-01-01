# Architecture Refactor Specification: Explicit Wiring

**Date:** January 1, 2026
**Status:** Proposed
**Goal:** Replace the "Mode Registry" pattern with an "Explicit Wiring" pattern to improve transparency and flexibility for researchers.

## 1. Problem Statement

The current architecture relies on a "Mode Registry" (e.g., `mode="scenic"`) and factory functions to configure experiments. This approach has several drawbacks:
*   **Obscurity:** Key experiment variables (the search space/concepts, the rules) are hidden behind "magic strings" and factory functions deep in the library.
*   **Rigidity:** Users cannot easily customize the experiment (e.g., "test only rain and cones") without modifying library files or creating complex new "Mode" subclasses.
*   **Coupling:** The `Mode` object unnecessarily couples the *domain* (Driving) with the *implementation* (Scenic/CARLA), making it hard to mix and match components (e.g., using a mock simulator for driving).
*   **Ambiguity:** Parameters like `image_generator_model` are passed into generic configs, even when running in modes (like Scenic) where they might not be relevant, causing confusion.

## 2. Proposed Architecture: "Explicit Wiring"

We will move to a design where the user's experiment script (`run_experiment.py`) acts as the explicit control center. The user will import components and "wire" them together manually.

### 2.1. Core Philosophy
*   **Explicit over Implicit:** If a component is used, it must be instantiated in the script.
*   **Composition over Inheritance:** The `ExperimentRunner` is composed of standalone parts (`Emitter`, `SearchAlgo`, `Concepts`), not a monolithic `Mode` object.
*   **Separation of Concerns:**
    *   **Emitter:** Defines the *Output Language* (e.g., Scenic Code, English Text).
    *   **ServerConfig:** Defines the *Execution Engine* (e.g., CARLA Simulator, Stable Diffusion).

### 2.2. Component Breakdown

#### A. Concepts (The Search Space)
*   **Current:** `mode.concept_catalog_factory()` (Hidden)
*   **New:** Simple Python lists.
*   **Usage:**
    ```python
    from scenic_builder.driving.concepts import get_standard_driving_concepts, FoggyWeather
    
    # Start with defaults
    concepts = get_standard_driving_concepts()
    
    # User customization (Standard List Operations)
    concepts.append(FoggyWeather(id="super_fog"))
    concepts = [c for c in concepts if "pedestrian" not in c.id]
    ```

#### B. Emitter (The Translator)
*   **Current:** Implied by `mode="scenic"`.
*   **New:** Explicit instantiation.
*   **Usage:**
    ```python
    from scenic_builder.emitters import ScenicEmitter
    
    # "I want to generate Scenic code"
    emitter = ScenicEmitter() 
    ```

#### C. Server Configuration (The Engine)
*   **Current:** Generic `ExperimentConfig` with loose fields.
*   **New:** A dedicated `ServerConfig` that captures all backend requirements.
*   **Usage:**
    ```python
    from scenic_builder.configs import ServerConfig
    
    # "I want to run this on a CARLA simulator at this address"
    server_config = ServerConfig(
        endpoint="http://localhost:8000",
        backend_type="carla_simulator", # Matches the Emitter's language
        carla_gpu=0
    )
    ```

#### D. Experiment Runner (The Orchestrator)
*   **Current:** `ExperimentRunner(mode_config, experiment_config)`
*   **New:** `ExperimentRunner(concepts, rules, emitter, server_config, ...)`
*   **Usage:**
    ```python
    runner = ExperimentRunner(
        concepts=concepts,
        rules=DRIVING_RULES,
        emitter=emitter,
        server_config=server_config,
        search_config=search_cfg,
        verification_config=verify_cfg
    )
    runner.run()
    ```

## 3. Implementation Plan

### Step 1: Component Exposure
*   Ensure `scenic_builder/driving_concepts.py` and `scenic_builder/driving_rules.py` allow easy importing of their concept lists and rule sets.
*   Ensure `scenic_builder/scenic_emitter.py` and `scenic_builder/tabletop_emitter.py` classes are easily importable.

### Step 2: Refactor `ServerConfig`
*   Move `image_generator`, `image_generator_device`, `carla_gpu`, etc., into a strictly typed `ServerConfig` data class.
*   Add a `backend_type` field to `ServerConfig` to validate compatibility with the Emitter.

### Step 3: Refactor `ExperimentRunner`
*   Modify `__init__` to accept the decomposed arguments.
*   Remove all references to `ModeConfig` and `ModeRegistry` within the runner.
*   Update `_initialize()` to use the passed-in instances instead of creating them from the mode.

### Step 4: Create Migration Examples
*   Create `examples/run_driving_v2.py`: Demonstrates the new explicit setup for Scenic.
*   Create `examples/run_tabletop_v2.py`: Demonstrates the new explicit setup for Tabletop/VLMs.

### Step 5: Deprecation
*   Add `DeprecationWarning` to `ModeRegistry` and `ModeConfig`.
*   Update documentation to reflect the new "Recipe" style of running experiments.

## 4. User Experience Example

A user wanting to run a Tabletop experiment with a specific Image Generator would write:

```python
from scenic_builder.tabletop.concepts import get_tabletop_concepts
from scenic_builder.emitters import PromptEmitter
from scenic_builder.configs import ServerConfig, SearchConfig
from scenic_builder.experiment_runner import ExperimentRunner

# 1. Setup
concepts = get_tabletop_concepts()
emitter = PromptEmitter()

# 2. Config
server_config = ServerConfig(
    endpoint="http://localhost:8000",
    backend_type="image_generator",
    generator_model="stable-diffusion-xl", # Clear ownership
    vlm_gpu=0
)

# 3. Run
runner = ExperimentRunner(
    concepts=concepts,
    emitter=emitter,
    server_config=server_config,
    search_config=SearchConfig(algo="beam", width=3)
)
runner.run()
```
