"""Scenic builder package exposing scene composition, rules, and beam search helpers."""

from .beam_search import run_gcd_beam_search
from .rules import RULES_EXT

# Auto-register modes on import (lazy to avoid circular imports)
def _register_modes():
    """Lazy registration to avoid circular imports."""
    from scenic_builder.mode_registry import register_scenic_mode, register_tabletop_mode
    register_scenic_mode()
    register_tabletop_mode()

# Register modes when module is imported
_register_modes()

__all__ = ["run_gcd_beam_search", "RULES_EXT"]
