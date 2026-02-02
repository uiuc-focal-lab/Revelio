"""
Concept Registry - Compile step for compositional concepts.

Handles:
- Registration of concept classes
- Tag inheritance expansion (child gets parent's tags)
- Validation (no cycles, no missing parents)
- Lookup by name
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Type

if TYPE_CHECKING:
    from scenic_builder.unified_scene_system import Concept

logger = logging.getLogger(__name__)


@dataclass
class ConceptDef:
    """Declarative concept definition for registry."""

    name: str
    concept_class: Type["Concept"]
    tags: List[str] = field(default_factory=list)
    inherits_from: Optional[str] = None


class ConceptRegistry:
    """
    Compiles and stores concept definitions.

    Responsibilities:
    - Register concept classes
    - Expand tag inheritance
    - Validate (no cycles, no missing parents)
    - Provide lookup by name
    """

    def __init__(self):
        self._concepts: Dict[str, ConceptDef] = {}
        self._compiled = False

    def register(self, concept_class: Type["Concept"], name: Optional[str] = None):
        """Register a concept class."""
        name = name or concept_class.__name__

        # Extract inheritance info from class
        inherits_from = getattr(concept_class, "inherits_from", None)
        base_tags = getattr(concept_class, "base_tags", [])

        self._concepts[name] = ConceptDef(
            name=name,
            concept_class=concept_class,
            tags=list(base_tags),
            inherits_from=inherits_from,
        )
        self._compiled = False

    def compile(self):
        """
        Expand inheritance and validate.

        Steps:
        1. Topological sort by inheritance
        2. Expand tags (child gets parent tags)
        3. Validate no cycles or missing parents
        4. Set _compiled_tags on concept classes
        """
        if self._compiled:
            return

        # Check for missing parents
        for name, cdef in self._concepts.items():
            if cdef.inherits_from and cdef.inherits_from not in self._concepts:
                raise ValueError(
                    f"Concept '{name}' inherits from unknown concept '{cdef.inherits_from}'"
                )

        # Topological sort
        sorted_names = self._topological_sort()

        # Expand tags in order
        for name in sorted_names:
            cdef = self._concepts[name]
            if cdef.inherits_from:
                parent_def = self._concepts[cdef.inherits_from]
                # Merge parent tags (parent tags come after child's own tags)
                all_tags = list(cdef.tags) + [
                    t for t in parent_def.tags if t not in cdef.tags
                ]
                cdef.tags = all_tags

            # Set compiled tags on the class
            cdef.concept_class._compiled_tags = set(cdef.tags)

        self._compiled = True
        logger.info(f"Compiled {len(self._concepts)} concepts")

    def _topological_sort(self) -> List[str]:
        """Sort concepts so parents come before children."""
        visited: Set[str] = set()
        result: List[str] = []

        def visit(name: str, path: Set[str]):
            if name in path:
                raise ValueError(f"Circular inheritance detected: {path}")
            if name in visited:
                return

            path.add(name)
            cdef = self._concepts[name]
            if cdef.inherits_from:
                visit(cdef.inherits_from, path)
            path.remove(name)

            visited.add(name)
            result.append(name)

        for name in self._concepts:
            visit(name, set())

        return result

    def get(self, name: str) -> Optional[Type["Concept"]]:
        """Get a concept class by name."""
        if not self._compiled:
            self.compile()
        cdef = self._concepts.get(name)
        return cdef.concept_class if cdef else None

    def get_all(self) -> List[Type["Concept"]]:
        """Get all registered concept classes."""
        if not self._compiled:
            self.compile()
        return [cdef.concept_class for cdef in self._concepts.values()]

    def get_all_defs(self) -> List[ConceptDef]:
        """Get all concept definitions."""
        if not self._compiled:
            self.compile()
        return list(self._concepts.values())


# Global registry instance
_registry = ConceptRegistry()


def register_concept(concept_class: Type["Concept"], name: Optional[str] = None):
    """Register a concept class with the global registry."""
    _registry.register(concept_class, name)
    return concept_class


def compile_concepts():
    """Compile all registered concepts (expand inheritance)."""
    _registry.compile()


def get_registry() -> ConceptRegistry:
    """Get the global concept registry."""
    return _registry


def clear_registry():
    """Clear the global registry (for testing)."""
    global _registry
    _registry = ConceptRegistry()
