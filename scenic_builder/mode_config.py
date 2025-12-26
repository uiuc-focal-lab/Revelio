"""
Mode Configuration System - Defines configuration for different pipeline modes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

from typing import TYPE_CHECKING, Callable, List, Optional

if TYPE_CHECKING:
    from scenic_builder.unified_scene_system import (
        CapabilitySet,
        CompositionEngine,
        Emitter,
        Linter,
        RuleEngine,
        SceneInitializer,
    )
    from scenic_builder.beam_search import ConceptTemplate
else:
    # Runtime imports to avoid circular dependencies
    from scenic_builder.unified_scene_system import (
        CapabilitySet,
        CompositionEngine,
        Emitter,
        Linter,
        RuleEngine,
        SceneInitializer,
    )
    # ConceptTemplate imported lazily in register functions to avoid circular import
    ConceptTemplate = None  # Will be imported when needed


@dataclass
class ModeConfig:
    """Complete configuration for a pipeline mode."""
    
    name: str
    initializer: SceneInitializer
    emitter: Emitter
    rule_engine: RuleEngine
    linter: Linter
    capabilities: Optional[CapabilitySet]
    concept_catalog_factory: Callable[[], List]  # List[ConceptTemplate] but avoid import
    
    def create_composition_engine(self) -> CompositionEngine:
        """Create configured composition engine."""
        return CompositionEngine(
            emitter=self.emitter,
            linter=self.linter,
            rule_engine=self.rule_engine,
            initializer=self.initializer,
        )

