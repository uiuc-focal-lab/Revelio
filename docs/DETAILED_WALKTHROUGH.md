# Detailed Code Walkthrough: QuaCerM Pipeline

This document provides a comprehensive walkthrough of how the QuaCerM codebase works, including the execution order and detailed function usage.

---

## Table of Contents

1. [System Architecture Overview](#1-system-architecture-overview)
2. [System Startup Flow](#2-system-startup-flow)
3. [Scene Generation Pipeline (scenic_builder)](#3-scene-generation-pipeline-scenic_builder)
4. [Evaluation Pipeline (scenic_eval)](#4-evaluation-pipeline-scenic_eval)
5. [Beam Search Execution Flow](#5-beam-search-execution-flow)
6. [Complete End-to-End Example](#6-complete-end-to-end-example)

---

## 1. System Architecture Overview

The system has two main pipelines:

### A. Scene Generation Pipeline (`scenic_builder/`)
- **Purpose**: Builds driving scenarios using a declarative concept system
- **Input**: Concept definitions (e.g., `WeatherPreset`, `PedestrianAhead`)
- **Output**: Scenic script files (`.scenic`) or tabletop scene descriptions
- **Key Components**:
  - Concepts → Scene IR → Linter → Rule Engine → Emitters

### B. Evaluation Pipeline (`scenic_eval/`)
- **Purpose**: Executes scenarios and evaluates VLMs
- **Input**: Scenic scripts or scene descriptions
- **Output**: Accuracy metrics, frames, logs
- **Key Components**:
  - Scenic Worker → CARLA → Frame Capture → VLM Service → Evaluation

---

## 2. System Startup Flow

### 2.1 Service Initialization (`start_services.sh`)

**Execution Order:**
```
1. start_services.sh
   ├─> Sets environment variables (VLM_HOST, VLM_PORT, SERVER_HOST, SERVER_PORT)
   ├─> Launches VLM service (background process)
   │   └─> python -m uvicorn scenic_eval.vlm_service:app --host ${VLM_HOST} --port ${VLM_PORT}
   └─> Launches Scenic eval server (foreground)
       └─> uvicorn scenic_eval.server:app --host ${SERVER_HOST} --port ${SERVER_PORT}
```

**Functions Called:**
- Shell script execution (no Python functions, just process spawning)

### 2.2 VLM Service Startup (`scenic_eval/vlm_service.py`)

**Execution Order:**
```
1. FastAPI app initialization
   └─> app = FastAPI(title="VLM Inference Service", version="0.1.0")

2. Global manager creation
   └─> _MANAGER = VLMManager()  # Singleton pattern

3. Endpoints registered:
   - GET /health → health()
   - POST /infer → infer(req: InferRequest)
```

**Key Functions:**
- `health()`: Returns service status, current model, device
- `infer(req)`: Main inference endpoint
  ```python
  def infer(req: InferRequest) -> InferResponse:
      # 1. Validate image path exists
      image_path = Path(req.image_path)
      if not image_path.exists():
          raise HTTPException(400, ...)
      
      # 2. Load model (lazy loading)
      _MANAGER.load(req.llm_name, cuda_device=req.vlm_cuda_device)
      
      # 3. Run inference
      text = _MANAGER.infer_image(
          req.prompt,
          str(image_path),
          max_new_tokens=req.max_new_tokens,
      )
      
      # 4. Return response
      return InferResponse(ok=True, text=text, ...)
  ```

### 2.3 Scenic Eval Server Startup (`scenic_eval/server.py`)

**Execution Order:**
```
1. FastAPI app initialization
   └─> app = FastAPI(title="Scenic→CARLA Eval Service", version="0.4.0")

2. Global variables initialized:
   - _VLM_SERVICE_URL = os.environ.get("VLM_SERVICE_URL", "http://127.0.0.1:38201/infer")
   - _SCENIC_IN_QUEUE = None
   - _SCENIC_OUT_QUEUE = None
   - _SCENIC_PROCESS = None

3. @app.on_event("startup") → startup_event()
   ├─> Creates multiprocessing context (spawn)
   ├─> Creates input/output queues
   └─> Spawns scenic worker process
       └─> _SCENIC_PROCESS = Process(target=run_scenic_worker, args=(in_queue, out_queue))

4. Endpoints registered:
   - POST /run_scenic_eval → run_scenic_eval(req: RunRequest)
```

**Key Functions:**

**`startup_event()`:**
```python
def startup_event():
    global _SCENIC_IN_QUEUE, _SCENIC_OUT_QUEUE, _SCENIC_PROCESS
    
    # Create multiprocessing queues
    _SCENIC_IN_QUEUE = _SCENIC_CTX.Queue()
    _SCENIC_OUT_QUEUE = _SCENIC_CTX.Queue()
    
    # Start worker process
    _SCENIC_PROCESS = _SCENIC_CTX.Process(
        target=run_scenic_worker,
        args=(_SCENIC_IN_QUEUE, _SCENIC_OUT_QUEUE),
        daemon=True,
    )
    _SCENIC_PROCESS.start()
```

**`shutdown_event()`:**
```python
def shutdown_event():
    # Send shutdown command
    if _SCENIC_IN_QUEUE is not None:
        _SCENIC_IN_QUEUE.put({"cmd": "shutdown"})
    # Wait for process to finish
    if _SCENIC_PROCESS is not None:
        _SCENIC_PROCESS.join(timeout=5)
```

---

## 3. Scene Generation Pipeline (scenic_builder)

### 3.1 Concept System Architecture

**Data Flow:**
```
Concept → IRBuilder → Modifiers → SceneIR → Linter → RuleEngine → Emitter → Artifact
```

### 3.2 Core Classes and Functions

#### A. Concept Base Class (`unified_scene_system.py`)

**Class Definition:**
```python
class Concept:
    def __init__(self, id, name, version, docs, tags, **params):
        self.id = id
        self.name = name
        self.params = params  # User-provided parameters
        ...
    
    def preconditions(self, ir: SceneIR) -> bool:
        """Check if concept can be applied to current IR"""
        return True  # Override in subclasses
    
    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        """Generate modifiers to apply to IR"""
        raise NotImplementedError
```

**Example Concept: `PedestrianAhead`** (`concepts.py`):
```python
class PedestrianAheadOnRoad(CountBoundMixin, SpawnLocationMixin, Concept):
    def preconditions(self, ir: SceneIR) -> bool:
        # Check capacity limits
        return self.has_capacity(ir, cls="Pedestrian", param="max_pedestrians")
    
    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        # Get parameters
        dist = self.params.get("distance", Range(1, 7))
        blueprint = self.pick_blueprint(...)
        
        # Create entity
        ped = b.new_entity(
            "Pedestrian",
            token="ped",
            blueprint=blueprint,
            attrs=self._spawn_attrs({"spawn_location": "lane"}),
            tags={"pedestrian", "on_road"}
        )
        
        # Set spatial relation
        b.set_rel(
            ped,
            RelSpec(
                anchor="ego",
                op="ahead_of",
                params={"distance": dist}
            ),
            heading=HeadingSpec("facing_anchor", value="ego")
        )
        
        return b.finalize()  # Returns plan dict
```

#### B. IRBuilder (`unified_scene_system.py`)

**Purpose**: Collects concept actions before applying to IR

**Key Methods:**
```python
class IRBuilder:
    def __init__(self, concept_id: str):
        self.concept_id = concept_id
        self._new_entities: List[Tuple] = []
        self._setrels: List[Tuple] = []
        self._constraints: List[Tuple] = []
        ...
    
    def new_entity(self, cls, *, token, blueprint=None, attrs=None, tags=None) -> Handle:
        """Register a new entity to be created"""
        h = Handle(token)
        self._new_entities.append((token, cls, attrs, tags, blueprint))
        return h  # Returns handle for later reference
    
    def set_rel(self, h: Handle, rel: RelSpec, heading=None):
        """Register a spatial relation"""
        self._setrels.append((h, rel, heading))
    
    def finalize(self) -> Dict[str, Any]:
        """Convert builder actions to plan dictionary"""
        return {
            "concept_id": self.concept_id,
            "new_entities": self._new_entities,
            "setrels": self._setrels,
            ...
        }
```

#### C. CompositionEngine (`unified_scene_system.py`)

**Purpose**: Applies concepts to build SceneIR, then emits artifacts

**Key Methods:**

**`apply_concepts(concepts, base_ir=None)`:**
```python
def apply_concepts(self, concepts: List[Concept], base_ir: Optional[SceneIR] = None) -> SceneIR:
    # 1. Initialize or use provided IR
    ir = base_ir or SceneIR()
    
    # 2. Ensure ego exists
    if "ego" not in ir.entities:
        ir.add_entity(Entity(id="ego", cls="Car", blueprint="vehicle.lincoln.mkz_2017", ...))
    
    # 3. Apply each concept
    for c in concepts:
        if not c.preconditions(ir):
            continue  # Skip if preconditions fail
        
        # 4. Build plan
        builder = IRBuilder(c.id)
        plan = c.instantiate(ir, builder)
        
        # 5. Realize plan (convert to modifiers, apply to IR)
        self._realize_plan(ir, c.id, plan)
    
    return ir
```

**`_realize_plan(ir, cid, plan)`:**
```python
def _realize_plan(self, ir: SceneIR, cid: str, plan: Dict[str, Any]) -> None:
    token_to_id: Dict[str, str] = {}
    
    # Phase 1: Create entities
    for token, cls, attrs, tags, blueprint in plan.get("new_entities", []):
        eid = ir.ensure_entity_id(cls)  # Generates unique ID like "Car_1"
        token_to_id[token] = eid
        mod = AddEntity(eid, cls, attrs=attrs, tags=tags, blueprint=blueprint, created_by=cid)
        mod.apply(ir)  # Adds entity to ir.entities
    
    # Phase 2: Set relations
    for h, rel, heading in plan.get("setrels", []):
        eid = token_to_id[h.token]  # Resolve handle to entity ID
        anchor = rel.anchor
        if isinstance(anchor, Handle):
            anchor = token_to_id[anchor.token]  # Resolve anchor handle
        
        rel2 = RelSpec(anchor=str(anchor), op=rel.op, params=rel.params)
        mod = SetRel(eid, rel2, heading, prov=cid)
        mod.apply(ir)  # Sets e.pos and e.heading
    
    # Phase 3: Add constraints, regions, etc.
    ...
```

**`emit(ir)`:**
```python
def emit(self, ir: SceneIR) -> ComposeResult:
    # 1. Run linter
    lint = self.linter.run(ir)
    
    # 2. Emit artifact (Scenic code or prompt text)
    out = self.emitter.lower_and_render(ir)
    
    # 3. Match rules
    matches = self.rule_engine.match(ir) if self.rule_engine else None
    
    return ComposeResult(
        ir=ir,
        lint=lint,
        artifact=out.artifact,  # The Scenic code or prompt
        emitter=self.emitter.__class__.__name__,
        degradations=DegradationLog(out.degradations),
        rules_matched=matches,
    )
```

#### D. Linter (`unified_scene_system.py`)

**Purpose**: Validates SceneIR structure before emission

**Key Method: `run(ir)`:**
```python
def run(self, ir: SceneIR) -> List[LintIssue]:
    issues: List[LintIssue] = []
    
    # Check 1: Missing anchors
    for e in ir.entities.values():
        if e.pos:
            anchor = e.pos.anchor
            if anchor not in ir.entities and anchor not in ir.regions:
                issues.append(LintIssue("ERROR", f"Missing anchor '{anchor}'", e.id))
    
    # Check 2: Self-anchors
    if e.pos.anchor == e.id:
        issues.append(LintIssue("ERROR", f"Self-anchor for {e.id}", e.id))
    
    # Check 3: Anchor cycles (topological sort)
    if self._has_anchor_cycle(ir):
        issues.append(LintIssue("ERROR", "Anchor cycle detected"))
    
    # Check 4: Constraint budget per entity
    ...
    
    return issues
```

#### E. ScenicEmitter (`unified_scene_system.py`)

**Purpose**: Converts SceneIR to Scenic code

**Key Method: `lower_and_render(ir)`:**
```python
def lower_and_render(self, ir: SceneIR) -> EmitResult:
    lines: List[str] = []
    dgs: List[Degradation] = []
    
    # 1. Emit headers (map, weather)
    town_ent = next((e for e in ir.entities.values() if e.cls == "TownConfig"), None)
    if town_ent:
        map_name = town_ent.attrs.get("town", "Town05")
        lines.append(f"param map = localPath('.../{map_name}.xodr')")
        lines.append(f"param carla_map = '{map_name}'")
    
    wline = self._weather_line(ir)
    if wline:
        lines.append(wline)  # e.g., "param weather = 'ClearNoon'"
    
    lines.append("model scenic.simulators.carla.model")
    
    # 2. Emit entities
    order = sorted(ir.entities.keys(), key=lambda k: (k != "ego", k))
    for eid in order:
        e = ir.entities[eid]
        if e.cls in {"WeatherConfig", "TownConfig"}:
            continue
        
        # Build constructor
        ctor = f"new {self._map_class(e.cls)}"
        if e.blueprint:
            ctor += f' with blueprint "{e.blueprint}"'
        
        # Emit position/heading
        if e.pos or e.heading:
            lines.append(f"{eid} = {ctor},  # concept: {e.created_by}")
            specs = []
            if e.pos:
                s, dg = self._pos_to_scenic(e.pos, e.created_by)
                specs.append(s)  # e.g., "ahead of ego by Uniform(1, 7)"
            if e.heading:
                hs, hdg = self._heading_to_scenic(e.heading, e.created_by)
                if hs:
                    specs.append(hs)  # e.g., "facing ego"
            lines.append("    " + ",\n    ".join(specs))
    
    # 3. Emit constraints
    for c in ir.constraints:
        s = self._constraint_to_scenic(c)
        if c.strength == "hard":
            lines.append(f"require {s}")
    
    return EmitResult("\n".join(lines), dgs)
```

**Helper: `_pos_to_scenic(rel, prov)`:**
```python
def _pos_to_scenic(self, rel: RelSpec, prov: Optional[str]) -> Tuple[str, List[Degradation]]:
    anchor = rel.anchor
    p = rel.params
    
    if rel.op == "ahead_of":
        dist = self._u(p.get("distance", 1.0))  # Uniform(1, 7)
        return (f"ahead of {anchor} by {dist}", [])
    
    if rel.op == "left_of":
        dist = self._u(p.get("distance", 1.0))
        return (f"left of {anchor} by {dist}", [])
    
    # ... other operators
```

#### F. RuleEngine (`unified_scene_system.py`)

**Purpose**: Matches scene configurations to questions/answers

**Key Method: `match(ir)`:**
```python
def match(self, ir: SceneIR) -> List[Dict[str, Any]]:
    matches = []
    
    # Sort rules by priority
    for r in sorted(self.rules, key=lambda x: x.priority):
        ctx = {"ego": ir.entities.get("ego")}
        ok = True
        
        # Check all preconditions
        for pre in r.preconditions:
            q = pre["query"]  # e.g., "find_entity"
            params = pre.get("params", {})
            res = self.qe.eval(ir, q, params, ctx)
            
            negate = bool(pre.get("not", False))
            truthy = bool(res)
            if negate:
                truthy = not truthy
            
            if not truthy:
                ok = False
                break
            
            # Bind result to context
            if "as" in pre and not negate and res:
                ctx[pre["as"]] = res
        
        if ok:
            matches.append({
                "rule": r.name,
                "question": r.question_templates[0],
                "answer": r.expected_answer,
                "evaluation_method": r.evaluation_method,
            })
    
    return matches
```

**QueryEngine Methods:**
```python
class QueryEngine:
    def eval(self, ir, qtype, params, ctx):
        if qtype == "find_entity":
            return self._first_entity(ir, type=params.get("type"), ...)
        
        if qtype == "is_ahead_of":
            a, b = params["entity_a"], params["entity_b"]
            pa = self._get_pos(ir, a)  # Uses HeuristicGeom
            pb = self._get_pos(ir, b)
            return pa[0] > pb[0]  # x coordinate comparison
        
        if qtype == "is_near":
            a, b, maxd = params["entity_a"], params["entity_b"], params["max_distance"]
            pa = self._get_pos(ir, a)
            pb = self._get_pos(ir, b)
            return math.hypot(pa[0] - pb[0], pa[1] - pb[1]) < maxd
```

---

## 4. Evaluation Pipeline (scenic_eval)

### 4.1 Main Entry Point: `/run_scenic_eval`

**Execution Flow:**
```
POST /run_scenic_eval
  ├─> run_scenic_eval(req: RunRequest)
  │   ├─> if req.eval_mode == "tabletop":
  │   │   └─> _run_tabletop_impl(req)
  │   └─> else:
  │       └─> _run_impl(req)  # Scenic + CARLA mode
```

### 4.2 Scenic + CARLA Mode (`_run_impl`)

**Execution Order:**
```python
def _run_impl(req: RunRequest) -> RunResult:
    # 1. Validate scenic file exists
    scenic_path = pathlib.Path(req.scenic_path)
    if not scenic_path.exists():
        raise HTTPException(400, ...)
    
    # 2. Create output directory
    run_id = f"{scenic_path.stem}_{timestamp_str()}"
    out_root = pathlib.Path(req.output_root) / run_id
    out_root.mkdir(parents=True, exist_ok=True)
    
    # 3. Copy scenario file
    scenario_path = out_root / "scenario.scenic"
    shutil.copy2(scenic_path, scenario_path)
    
    # 4. Build config for worker
    config = {
        "scenic_path": str(scenario_path),
        "run_dir": str(out_root),
        "num_examples": req.num_examples,
        ...
    }
    
    # 5. Send task to scenic worker
    task_id = str(uuid.uuid4())
    _SCENIC_IN_QUEUE.put({"cmd": "run", "task_id": task_id, "config": config})
    
    # 6. Process events from worker
    kept_paths = []
    success_entries = []
    correct = 0
    
    while not finished:
        event = _SCENIC_OUT_QUEUE.get(timeout=0.1)
        
        if event["type"] == "frame":
            # 7. Call VLM service
            vlm_result = _call_vlm_inference(
                req.llm_name,
                req.prompt,
                event["frame_path"],
                cuda_device=req.vlm_cuda_device,
            )
            
            # 8. Evaluate response
            response_text = vlm_result.get("text", "")
            contains = evaluate_response(
                response_text,
                req.expected_answer,
                method=req.evaluation_method,
            )
            
            correct += int(contains)
            kept_paths.append(event["frame_path"])
            success_entries.append({...})
        
        elif event["type"] == "done":
            scenic_done = True
    
    # 9. Return results
    return RunResult(accuracy=correct/total, ...)
```

### 4.3 Scenic Worker (`scenic_worker.py`)

**Execution Order:**
```python
def run_scenic_worker(in_queue, out_queue):
    while True:
        message = in_queue.get()
        if message["cmd"] == "shutdown":
            break
        if message["cmd"] == "run":
            _execute_task(message["task_id"], message["config"], out_queue)

def _execute_task(task_id, cfg, out_queue):
    # 1. Parse config
    scenic_path = Path(cfg["scenic_path"])
    run_dir = Path(cfg["run_dir"])
    num_examples = int(cfg["num_examples"])
    use_frame_num = int(cfg["use_frame_num"])
    ...
    
    # 2. Ensure CARLA is running
    ensure_carla_running(
        name=carla_name,
        image=carla_image,
        rpc_port=carla_rpc_port,
        gpu_device=carla_gpu_device,
    )
    
    # 3. Attempt loop
    success_count = 0
    attempts = 0
    max_attempts = max(num_examples * 3, num_examples + 2)
    
    while success_count < num_examples and attempts < max_attempts:
        # 3a. Select seed
        if attempts < len(provided_seeds):
            seed = provided_seeds[attempts]
        else:
            seed = random.randrange(1_000_000)
        attempts += 1
        
        # 3b. Create attempt directory
        attempt_frames = run_dir / f"tmp_frames_attempt_{attempts:02d}"
        attempt_frames.mkdir(parents=True, exist_ok=True)
        
        # 3c. Start frame capture process
        cap_proc, cap_log_fh = capture_frames_for_ego(
            rpc_port=carla_rpc_port,
            out_dir=str(attempt_frames),
            num_frames=max_frames,
            log_path=str(capture_log_path),
        )
        
        # 3d. Start Scenic process
        scenic_proc = start_scenic_process(
            str(scenic_path),
            scenic_time_seconds,
            seed,
            rpc_port=carla_rpc_port,
        )
        
        # 3e. Wait for frame
        kept = _wait_for_frame(
            attempt_frames,
            use_frame_num,
            frame_wait_timeout,
            scenic_proc,
        )
        
        # 3f. Stop Scenic process
        scenic_stdout, scenic_stderr = stop_scenic_process(scenic_proc)
        
        # 3g. Stop capture process
        if cap_proc.poll() is None:
            cap_proc.terminate()
            cap_proc.wait(timeout=2)
        
        # 3h. Validate frame
        if kept is None:
            out_queue.put({"type": "attempt", "status": "no_frame", ...})
            continue
        
        # 3i. Clean and copy frame
        kept_final = clean_keep_frame(attempt_frames, use_frame_num)
        if not _wait_for_complete(kept_final):
            continue
        
        # 3j. Save final frame
        final_frame = output_root / f"frame_{success_count:02d}_seed_{seed}.png"
        final_array = output_root / f"frame_{success_count:02d}_seed_{seed}.npy"
        if npy_source.exists():
            arr = np.load(npy_source)
            np.save(final_array, arr)
            Image.fromarray(arr.astype(np.uint8), mode="RGB").save(final_frame)
        
        # 3k. Send frame event
        out_queue.put({
            "type": "frame",
            "seed": seed,
            "frame_path": str(final_frame),
            ...
        })
        
        success_count += 1
    
    # 4. Send done event
    out_queue.put({"type": "done", "frames": success_count})
```

**Helper Functions:**

**`start_scenic_process()`** (`scenic_runner.py`):
```python
def start_scenic_process(scenic_path, seconds, seed, rpc_port=2000):
    env = os.environ.copy()
    env["SDL_AUDIODRIVER"] = "dummy"
    env["SDL_VIDEODRIVER"] = "dummy"
    env["CARLA_PORT"] = str(rpc_port)
    
    cmd = [
        "scenic",
        scenic_path,
        "--simulate",
        "--model", "scenic.simulators.carla.model",
        "--param", "render", "0",
        "--time", str(seconds),
        "--seed", str(seed),
        "--2d",
    ]
    
    return subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
```

**`capture_frames_for_ego()`** (`capture_ego.py`):
```python
def capture_frames_for_ego(rpc_port, out_dir, num_frames, log_path):
    # Spawns a separate process that:
    # 1. Connects to CARLA
    # 2. Finds ego vehicle
    # 3. Attaches camera
    # 4. Captures frames periodically
    # 5. Saves as ego_XXXXXX.png and ego_XXXXXX.npy
    ...
```

### 4.4 VLM Inference (`_call_vlm_inference`)

**Execution Order:**
```python
def _call_vlm_inference(llm_name, prompt, frame_path, *, cuda_device):
    # 1. Build payload
    payload = {
        "llm_name": llm_name,
        "prompt": prompt,
        "image_path": frame_path,
        "vlm_cuda_device": cuda_device,
        "max_new_tokens": 128,
    }
    
    # 2. Send HTTP POST request
    data = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        _VLM_SERVICE_URL,  # http://127.0.0.1:38201/infer
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    
    # 3. Get response
    with urllib_request.urlopen(req, timeout=_VLM_SERVICE_TIMEOUT) as resp:
        body = resp.read().decode("utf-8")
        parsed = json.loads(body)
    
    # 4. Return text
    return parsed  # {"text": "...", "model_used": "...", "device": "..."}
```

**VLM Service Handler** (`vlm_service.py`):
```python
@app.post("/infer")
def infer(req: InferRequest) -> InferResponse:
    # 1. Validate image
    image_path = Path(req.image_path)
    if not image_path.exists():
        raise HTTPException(400, ...)
    
    # 2. Load model (lazy, cached)
    _MANAGER.load(req.llm_name, cuda_device=req.vlm_cuda_device)
    
    # 3. Run inference
    text = _MANAGER.infer_image(
        req.prompt,
        str(image_path),
        max_new_tokens=req.max_new_tokens,
    )
    
    return InferResponse(ok=True, text=text, ...)
```

**VLMManager** (`vlm.py`):
```python
class VLMManager:
    def load(self, llm_name, cuda_device=0):
        if self.current_name == llm_name and self.current_device == f"cuda:{cuda_device}":
            return  # Already loaded
        
        # Load model based on name
        if llm_name.startswith("hf:"):
            model_name = llm_name[3:]
            self.model = AutoModelForCausalLM.from_pretrained(...)
            self.processor = AutoProcessor.from_pretrained(...)
        ...
        
        self.current_name = llm_name
        self.current_device = f"cuda:{cuda_device}"
    
    def infer_image(self, prompt, image_path, max_new_tokens=128):
        # 1. Load image
        image = Image.open(image_path)
        
        # 2. Process inputs
        inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # 3. Generate
        outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        
        # 4. Decode
        text = self.processor.decode(outputs[0], skip_special_tokens=True)
        return text
```

### 4.5 Response Evaluation (`utils.py`)

**Function: `evaluate_response()`:**
```python
def evaluate_response(
    response_text: str,
    expected_answer: str,
    method: str = "answer-in-response",
    options: Optional[List[str]] = None,
) -> bool:
    if method == "mcq":
        # Match option labels (A, B, C, D)
        ...
    elif method == "answer-in-response":
        # Case-insensitive substring match
        response_lower = response_text.lower()
        expected_lower = expected_answer.lower()
        return expected_lower in response_lower
    else:
        # Fallback to substring match
        return expected_answer.lower() in response_text.lower()
```

---

## 5. Beam Search Execution Flow

### 5.1 Entry Point (`beam_search.py`)

**Function: `run_gcd_beam_search()`**

**Execution Order:**
```python
def run_gcd_beam_search(
    seed=None,
    beam_width=3,
    max_depth=3,
    concept_catalog: List[ConceptTemplate],
    scenic_eval_config: Optional[ScenicEvalConfig] = None,
    ...
):
    # 1. Initialize
    if seed is not None:
        random.seed(seed)
    
    # 2. Choose rule engine and emitter based on mode
    if scenic_eval_config and scenic_eval_config.extra_payload.get("eval_mode") == "tabletop":
        rule_engine = RuleEngine(TABLETOP_RULES)
        emitter = TabletopEmitter()
    else:
        rule_engine = RuleEngine(RULES_EXT)
        emitter = ScenicEmitter(scenic_capabilities)
    
    # 3. Create composition engine
    engine = CompositionEngine(emitter=emitter, linter=linter, rule_engine=rule_engine)
    
    # 4. Initialize memory and cache
    memory = ConceptMemory(memory_path)
    eval_cache: Dict[str, Tuple[ScenicEvalResult, Optional[str]]] = {}
    
    # 5. Initialize beam with empty scene
    base_ir = SceneIR()
    initial_ir = engine.apply_concepts([], base_ir=base_ir)  # Creates ego
    initial_state = BeamState(
        ir=initial_ir,
        applied=[],
        score=_score(initial_ir, rule_engine),
        concept_snippets=[],
        concepts={},
    )
    beam: List[BeamState] = [initial_state]
    
    # 6. Beam search loop
    for depth_index in range(max_depth):
        candidates: List[BeamState] = []
        
        for state in beam:
            # 6a. Compute rigid lockset (concepts that can't be modified)
            rigid_ids = evaluate_rigid(state.ir) if evaluate_rigid else []
            lockset = set()
            for cid in rigid_ids:
                ws = state.ir.concept_writes.get(cid)
                if ws:
                    lockset |= ws
            
            # 6b. Select concepts (exploit/explore)
            exploit_pool = [tpl for tpl in concept_catalog if memory.has(tpl)]
            explore_pool = [tpl for tpl in concept_catalog if not memory.has(tpl)]
            
            k = min(exploit_k0 + depth_index * exploit_k_delta, exploit_k_max)
            m = max(explore_m0 - depth_index * explore_m_delta, 0)
            
            exploit_pool.sort(key=lambda c: memory.mean(c), reverse=True)
            exploit_sel = exploit_pool[:k]
            explore_sel = random.sample(explore_pool, min(m, len(explore_pool)))
            
            templates = exploit_sel + explore_sel
            random.shuffle(templates)
            
            # 6c. Try adding new concepts
            for tpl in templates:
                concept = tpl.spawn()
                if not concept.preconditions(state.ir):
                    continue
                
                ir_copy = _clone_ir(state.ir)
                ir_new = engine.apply_concepts([concept], base_ir=ir_copy)
                
                # Check lockset conflict
                ws_new = ir_new.concept_writes.get(concept.id, set())
                if lockset & ws_new:
                    continue
                
                # Lint check
                issues = linter.run(ir_new)
                if any(i.level == "ERROR" for i in issues):
                    continue
                
                # Build candidate
                concept_map = dict(state.concepts)
                concept_map[concept.id] = concept
                candidate_state = build_candidate(
                    ir_new,
                    f"{concept.id}:add",
                    state,
                    depth_index,
                    concept,
                    concept_map,
                )
                if candidate_state:
                    candidates.append(candidate_state)
            
            # 6d. Try removing concepts
            for concept_id, concept_inst in state.concepts.items():
                targets = list(concept_inst.find_targets(state.ir))
                for eid in targets:
                    rem = _wrap_plan_remove(concept_inst, eid)
                    ir_removed = engine.apply_concepts([rem], base_ir=_clone_ir(state.ir))
                    # ... validation and candidate building ...
            
            # 6e. Try modifying concepts
            # ... similar to remove ...
        
        # 6f. Select top candidates
        if not candidates:
            break
        
        if stochastic:
            noisy = [(s.score + random.random() * selection_noise, s) for s in candidates]
            noisy.sort(key=lambda x: x[0], reverse=True)
            beam = [s for _, s in noisy[:beam_width]]
        else:
            candidates.sort(key=lambda s: s.score, reverse=True)
            beam = candidates[:beam_width]
    
    # 7. Select best state
    evaluated_states = [s for s in beam if s.service_accuracy is not None]
    if evaluated_states:
        worst = min(evaluated_states, key=lambda s: s.service_accuracy)
    else:
        worst = max(beam, key=lambda s: s.score)
    
    # 8. Emit final artifact
    result = engine.emit(worst.ir)
    memory.save()
    return worst, result.artifact, logs
```

**Helper: `build_candidate()`:**
```python
def build_candidate(
    ir_candidate: SceneIR,
    action_label: str,
    parent_state: BeamState,
    depth_index: int,
    concept: Concept,
    concept_map: Dict[str, Concept],
) -> Optional[BeamState]:
    # 1. Match rules
    matches = rule_engine.match(ir_candidate)
    
    # 2. Collect prompt snippets
    prompt_context = collect_prompt_snippets(ir_candidate, [concept])
    
    # 3. Compute base score
    base_score = _score_with_matches(ir_candidate, matches)
    score_val = base_score
    
    # 4. If evaluation config provided, run evaluation
    if scenic_eval_config is not None:
        # 4a. Emit artifact
        render_output = engine.emitter.lower_and_render(ir_candidate)
        artifact_text = render_output.artifact
        
        # 4b. Build prompt
        prompt_parts = list(concept_snippets)
        if matches:
            top_match = matches[0]
            prompt_parts.append(top_match.get("question"))
            expected = top_match.get("answer")
        
        if prompt_parts:
            prompt = "\n".join(prompt_parts)
        
        # 4c. Check cache
        cache_key = hashlib.sha1((artifact_text + prompt + expected).encode()).hexdigest()
        cached = eval_cache.get(cache_key)
        
        if cached is None:
            # 4d. Materialize scenic file
            tmp_file = _materialize_scenic(artifact_text, temp_root_path)
            
            # 4e. Call evaluation service
            result = call_scenic_eval(
                scenic_eval_config,
                tmp_file,
                prompt=prompt,
                expected_answer=expected,
            )
            
            # 4f. Cache result
            eval_cache[cache_key] = (result, str(tmp_file))
            
            # 4g. Cleanup
            tmp_file.unlink()
        else:
            result, run_path = cached
        
        # 4h. Update score based on accuracy
        if result.accuracy < 0:
            return None  # Error, prune candidate
        
        accuracy = result.accuracy
        if accuracy is not None:
            score_val = base_score - accuracy  # Lower accuracy = higher score (harder scene)
    
    # 5. Create and return candidate state
    candidate_state = BeamState(
        ir=ir_candidate,
        applied=parent_state.applied + [action_label],
        score=score_val,
        service_accuracy=accuracy,
        service_prompt=prompt,
        service_expected=expected,
        ...
    )
    
    return candidate_state
```

---

## 6. Complete End-to-End Example

### Scenario: Using Beam Search to Find Hard Scenarios

**Execution Flow:**

```
1. User runs: python -m scenic_builder.demo --eval-endpoint http://localhost:18123 --beam

2. demo.py main():
   ├─> Parses arguments
   ├─> Creates ScenicEvalConfig
   ├─> Builds concept catalog
   └─> Calls run_gcd_beam_search(...)

3. run_gcd_beam_search():
   ├─> Initializes engine, linter, rule_engine
   ├─> Creates initial state (empty scene with ego)
   └─> For each depth:
       ├─> For each state in beam:
       │   ├─> Selects concepts (exploit/explore)
       │   ├─> Tries adding concepts
       │   │   ├─> Checks preconditions
       │   │   ├─> Applies concept → IR
       │   │   ├─> Runs linter
       │   │   └─> build_candidate():
       │   │       ├─> Matches rules
       │   │       ├─> Emits Scenic code
       │   │       ├─> Calls call_scenic_eval()
       │   │       └─> Returns candidate with accuracy
       │   ├─> Tries removing/modifying concepts
       │   └─> Collects all candidates
       └─> Selects top beam_width candidates

4. call_scenic_eval():
   ├─> Builds HTTP payload
   └─> POSTs to /run_scenic_eval

5. server.py run_scenic_eval():
   ├─> Creates output directory
   ├─> Sends task to scenic worker
   └─> Processes events:
       ├─> Receives "frame" events
       ├─> Calls VLM service for each frame
       ├─> Evaluates responses
       └─> Returns accuracy

6. scenic_worker.py _execute_task():
   ├─> Ensures CARLA running
   └─> For each attempt:
       ├─> Starts frame capture
       ├─> Starts Scenic process
       ├─> Waits for frame
       ├─> Stops processes
       └─> Sends "frame" event

7. VLM service infer():
   ├─> Loads model (if needed)
   ├─> Runs inference
   └─> Returns text response

8. Back to beam_search:
   ├─> Updates memory with concept performance
   ├─> Selects best state (lowest accuracy = hardest)
   └─> Returns final scene and logs
```

---

## Key Design Patterns

1. **Builder Pattern**: `IRBuilder` collects actions before applying
2. **Modifier Pattern**: `Modifier` classes encapsulate IR changes
3. **Strategy Pattern**: Different emitters (ScenicEmitter, TabletopEmitter, PromptEmitter)
4. **Singleton Pattern**: `VLMManager` is a global singleton
5. **Worker Pattern**: Separate processes for Scenic execution and VLM inference
6. **Queue-based Communication**: Multiprocessing queues for async communication

---

## Data Structures

### SceneIR
```python
@dataclass
class SceneIR:
    entities: Dict[str, Entity]  # e.g., {"ego": Entity(...), "Car_1": Entity(...)}
    regions: Dict[str, Region]
    constraints: List[Constraint]
    behaviors: List[Behavior]
    type_counters: Dict[str, int]  # For generating unique IDs
    concept_writes: Dict[str, Set[Tuple[str, str]]]  # Track what each concept modified
    metadata: Dict[str, Any]
```

### Entity
```python
@dataclass
class Entity:
    id: str  # e.g., "ego", "Car_1"
    cls: str  # e.g., "Car", "Pedestrian", "Prop"
    attrs: Dict[str, Any]  # Custom attributes
    tags: Set[str]  # Tags for filtering
    blueprint: Optional[str]  # CARLA blueprint name
    pos: Optional[RelSpec]  # Spatial relation
    heading: Optional[HeadingSpec]  # Orientation
    created_by: Optional[str]  # Concept ID that created this
    modified_by: List[str]  # Concept IDs that modified this
```

### RelSpec
```python
@dataclass
class RelSpec:
    anchor: str  # Entity ID to anchor to (e.g., "ego")
    op: str  # "ahead_of", "left_of", "right_of", "offset_by", etc.
    frame: FrameRef  # "anchor" or "road"
    params: Dict[str, Any]  # e.g., {"distance": Range(1, 7)}
```

---

This walkthrough covers the complete execution flow from system startup through scene generation, evaluation, and beam search. Each function's role and execution order is detailed to provide a comprehensive understanding of the codebase.

