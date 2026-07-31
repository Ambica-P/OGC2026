"""Compatibility surface for the phase modules.

The uploaded construction policies historically imported ``preprocessing``.
The current source of truth is :class:`phase0.graph_builder.GraphBuilder`;
this module keeps that older import contract without duplicating preprocessing.
"""

from phase0.graph_builder import GraphBuilder, PreprocessedInstance


def preprocessed(instance):
    """Return an already-preprocessed instance unchanged."""
    if not isinstance(instance, PreprocessedInstance):
        raise TypeError(
            "Construction and optimization require a PreprocessedInstance; "
            "call GraphBuilder.build(raw_instance) first."
        )
    return instance


__all__ = ["GraphBuilder", "PreprocessedInstance", "preprocessed"]