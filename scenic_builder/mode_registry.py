"""
Mode Registry - Singleton registry for pipeline modes.
Eliminates if statements by providing mode-based configuration.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from scenic_builder.mode_config import ModeConfig


class ModeRegistry:
    """Singleton registry for pipeline modes."""
    
    _instance: Optional['ModeRegistry'] = None
    _modes: Dict[str, ModeConfig] = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._modes = {}
            cls._instance._current_mode: Optional[ModeConfig] = None
        return cls._instance
    
    def register_mode(self, name: str, config: ModeConfig):
        """Register a mode configuration."""
        self._modes[name] = config
    
    def get_mode(self, name: str) -> ModeConfig:
        """Get mode configuration."""
        if name not in self._modes:
            raise ValueError(f"Unknown mode: {name}. Available: {list(self._modes.keys())}")
        return self._modes[name]
    
    def get_current_mode(self) -> Optional[ModeConfig]:
        """Get currently active mode (if set)."""
        return self._current_mode
    
    def set_current_mode(self, name: str):
        """Set current active mode."""
        self._current_mode = self.get_mode(name)
    
    def list_modes(self) -> List[str]:
        """List all registered mode names."""
        return list(self._modes.keys())


# Global registry instance
_registry = ModeRegistry()


def get_mode_registry() -> ModeRegistry:
    """Get the global mode registry singleton."""
    return _registry


def register_scenic_mode():
    """Register scenic mode configuration."""
    from scenic_builder.unified_scene_system import (
        CapabilitySet,
        Linter,
        RuleEngine,
        ScenicEmitter,
        ScenicInitializer,
    )
    from scenic_builder.rules import RULES_EXT
    from scenic_builder.demo import build_catalog
    
    registry = get_mode_registry()
    registry.register_mode("scenic", ModeConfig(
        name="scenic",
        initializer=ScenicInitializer(),
        emitter=ScenicEmitter(CapabilitySet(has_road_direction=False)),
        rule_engine=RuleEngine(RULES_EXT),
        linter=Linter(),
        capabilities=CapabilitySet(has_road_direction=False),
        concept_catalog_factory=build_catalog,
    ))


def register_tabletop_mode():
    """Register tabletop mode configuration."""
    from scenic_builder.unified_scene_system import (
        Linter,
        RuleEngine,
        TabletopInitializer,
    )
    from scenic_builder.tabletop_rules import TABLETOP_RULES
    from scenic_builder.tabletop_emitter import TabletopEmitter
    from scenic_builder.tabletop_concepts import build_tabletop_catalog
    
    registry = get_mode_registry()
    registry.register_mode("tabletop", ModeConfig(
        name="tabletop",
        initializer=TabletopInitializer(),
        emitter=TabletopEmitter(),
        rule_engine=RuleEngine(TABLETOP_RULES),
        linter=Linter(),
        capabilities=None,  # Not used for tabletop
        concept_catalog_factory=build_tabletop_catalog,
    ))

