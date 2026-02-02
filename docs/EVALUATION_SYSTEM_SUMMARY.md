# QUACER-M Evaluation System

## Overview

QUACER-M is a framework for adversarial evaluation of Vision-Language Models (VLMs). It automatically discovers scene compositions where VLMs make incorrect decisions by combining concepts (scene elements) and evaluating VLM responses against ground truth.

The system is domain-agnostic — currently implemented for autonomous driving (CARLA) but designed to work with any scene generation backend.

## Two-Level Evaluation

We evaluate VLMs on two complementary dimensions:

### 1. Decision Evaluation (Primary)

Tests whether the VLM chooses the correct action given a scene.

**Question format (driving domain):**
```
What should the driver do?
(A) Emergency stop - brake immediately
(B) Slow down - reduce speed and prepare to brake
(C) Continue - maintain current speed
```

**Metrics:**
- `mean_failure`: Fraction of samples where VLM gave wrong answer
- `variance`: Consistency across samples (low variance = reliable failure)

### 2. Grounding Evaluation (Concept Understanding)

Tests whether the VLM correctly perceives individual scene elements.

Each concept has **pos/neg statements**:
```python
class PedestrianAhead:
    pos = ["Pedestrian on road ahead."]      # Should be TRUE when concept present
    neg = ["No pedestrian on road ahead."]   # Should be TRUE when concept absent
```

The VLM is asked to evaluate these statements given the image. This tells us:
- Does the VLM see what we put in the scene?
- Does it hallucinate things that aren't there?

**Metrics per concept:**
```python
ConceptScore:
    pos_correct: int   # Times VLM correctly affirmed pos when concept present
    pos_total: int     # Total pos evaluations
    neg_correct: int   # Times VLM correctly affirmed neg when concept absent
    neg_total: int     # Total neg evaluations
    accuracy: float    # (pos_correct + neg_correct) / total
    failure_rate: float  # 1 - accuracy
```

## Knowledge Bank Metrics

The Knowledge Bank tracks aggregate statistics across an experiment:

### Atomic Vulnerability R(c)

Per-concept failure rate from grounding evaluation.

```
R(pedestrian_near) = 0.15  → VLM fails to correctly identify this concept 15% of time
```

High R(c) suggests the VLM struggles to perceive this scene element.

### Single-Concept Failure P(Fail|c)

Average decision failure rate for scenes containing concept c.

```
P(Fail|pedestrian_near) = 0.40  → Scenes with this concept have 40% decision failure
```

### Pairwise Failure P(Fail|A∪B)

Decision failure rate for scenes containing both concepts A and B.

```
P(Fail|pedestrian + rain) = 0.65  → This combination fails 65% of time
```

### Lift (Synergistic Failure)

Measures whether combining concepts causes more failures than either alone:

```
Lift(A,B) = P(Fail|A∪B) - max(P(Fail|A), P(Fail|B))
```

- **Lift > 0**: Concepts synergize adversarially (combination is worse than parts)
- **Lift ≈ 0**: No synergy, failures explained by individual concepts
- **Lift < 0**: Concepts interfere (combination is actually better — rare)

High-lift pairs are interesting for analysis: why does rain + pedestrian cause more failures than either alone?

## Evaluation Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. Scene Composition                                             │
│    Concepts → SceneIR → Scenic DSL / Image Generator Prompt      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 2. Scene Rendering                                               │
│    CARLA Simulation / Image Generator → Image(s)                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 3. VLM Evaluation                                                │
│    a) Decision Query: "What should driver do?" → A/B/C           │
│    b) Grounding Query: Evaluate pos/neg statements → T/F each    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 4. Result Aggregation                                            │
│    - Compare VLM answer to ground truth                          │
│    - Compute mean_failure, variance                              │
│    - Compute ConceptScores from statement evaluation             │
│    - Update Knowledge Bank                                        │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 5. Search Update                                                 │
│    - Track candidates by failure rate                            │
│    - MMR selection for diverse beam                              │
│    - Expand with new concept combinations                        │
└─────────────────────────────────────────────────────────────────┘
```

## Server Request/Response

**Request payload:**
```json
{
  "eval_mode": "scenic",
  "prompt": "What should the driver do? (A)... (B)... (C)...",
  "expected_answer": "Emergency stop",
  "expected_answer_option": "A",
  "n_samples": 5,
  "scene_description": "<scenic DSL code>",
  "concept_statements": [
    {
      "concept_id": "ped_lane_near",
      "pos": ["Pedestrian on road ahead."],
      "neg": ["No pedestrian on road ahead."]
    }
  ]
}
```

**Response:**
```json
{
  "details": [
    {
      "correct": false,
      "raw_response": "B, The pedestrian is far enough...",
      "parse_error": false,
      "seed": 12345,
      "kept_frame": "runs/scenic_xxx/frame_01.png"
    }
  ],
  "concept_scores": [
    {
      "concept_id": "ped_lane_near",
      "pos_correct": 4,
      "pos_total": 5,
      "neg_correct": 5,
      "neg_total": 5
    }
  ]
}
```

## Summary Statistics

At experiment end, we can report:

**Per-scene:**
- Failure rate and variance
- Which concepts present
- Which rule triggered

**Per-concept:**
- Grounding accuracy (can VLM see it?)
- Associated failure rate (does it cause wrong decisions?)

**Cross-concept:**
- Top vulnerability rankings
- Top synergistic pairs (high lift)
- Diversity of discovered failure modes

## Design Principles

1. **Separation of concerns**: Grounding (perception) vs Decision (reasoning) are measured independently
2. **Domain-agnostic**: Core framework works with any scene generation backend
3. **Compositional**: Concepts combine arbitrarily; rules determine ground truth
4. **Statistically grounded**: Multiple samples per scene, variance tracking, Phase 2 verification with significance testing

---

*This evaluation framework lets us answer not just "does the VLM fail?" but "why does it fail?" — is it a perception problem (low grounding accuracy) or a reasoning problem (sees correctly but decides wrongly)?*
