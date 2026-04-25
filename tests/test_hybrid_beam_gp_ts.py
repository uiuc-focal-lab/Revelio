"""Tests for hybrid beam → GP Thompson (isolated module)."""

import numpy as np
import pytest

from scenic_builder.hybrid_beam_gp_ts import (
    GPThompsonSampling,
    canonical_pool_key,
    feature_vector_from_proposal,
)
from scenic_builder.search import create_search_algorithm


def test_canonical_pool_key_strips_modifier_instance():
    concept_to_idx = {"a": 0, "b": 1, "mod": 2}
    key = canonical_pool_key(["a", "mod_0", "b"], concept_to_idx)
    assert key == frozenset({"a", "b", "mod"})


def test_canonical_pool_key_base_ids_unchanged():
    concept_to_idx = {"x": 0, "y": 1}
    key = canonical_pool_key(["x", "y"], concept_to_idx)
    assert key == frozenset({"x", "y"})


def test_feature_vector_from_proposal_resolves_instances():
    concept_to_idx = {"a": 0, "b": 1}
    n_features = 2

    def make_vec(ids):
        x = np.zeros(n_features)
        for i in ids:
            x[concept_to_idx[i]] = 1.0
        return x

    v = feature_vector_from_proposal(["a", "b_0"], concept_to_idx, n_features, make_vec)
    assert v[0] == 1.0 and v[1] == 1.0


def test_create_search_algorithm_registers_hybrid():
    from scenic_builder.data_types import SearchConfig
    from scenic_builder.knowledge_bank import KnowledgeBank
    from scenic_builder.unified_scene_system import RuleEngine

    kb = KnowledgeBank()
    re = RuleEngine([])
    cfg = SearchConfig(max_scenes=5, beam_phase_scenes=2)
    algo = create_search_algorithm("hybrid_beam_gp_ts", cfg, re, kb)
    assert algo.__class__.__name__ == "HybridBeamGPThompson"


def test_gp_thompson_refit_and_sample():
    pytest.importorskip("sklearn")
    from scenic_builder.data_types import SearchConfig
    from scenic_builder.knowledge_bank import KnowledgeBank
    from scenic_builder.unified_scene_system import RuleEngine

    kb = KnowledgeBank()
    re = RuleEngine([])
    cfg = SearchConfig(max_scenes=10)
    gp = GPThompsonSampling(cfg, re, kb)
    gp.n_features = 3
    gp._train_rows = []
    gp._train_y = []
    X0 = np.array([1.0, 0.0, 0.0])
    X1 = np.array([0.0, 1.0, 0.0])
    gp.seed_training_observations([X0, X1], [0.9, 0.1])
    assert gp._gpr is not None
    pred = gp._gpr.predict(np.array([[1.0, 0.0, 0.0]]))
    assert pred.shape == (1,)
