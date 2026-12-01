"""Model kinds. Each kind names what it decides, which collections it is trained for, and how
rag-api turns a version's arrays into the object a search uses. A kind is registered by the module
that implements it (the models of the next phases); this module only holds the table, so serving and
training agree on the names.

`load` must validate the arrays (shapes, dtypes, ranges) and raise on anything unexpected: a version
that fails to load is never used (the search takes the rule and says why).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from rag_api.config import COLLECTIONS

GLOBAL = "*"  # one model for every collection (the router)


@dataclass(frozen=True)
class Kind:
    name: str
    title: str
    rule: str  # what is used when the model is not: shown next to every decision
    load: Callable[[dict[str, np.ndarray], dict[str, Any]], Any]  # (arrays, metrics) -> model
    collections: tuple[str, ...] = COLLECTIONS  # or (GLOBAL,)


KINDS: dict[str, Kind] = {}


def register_kind(kind: Kind) -> Kind:
    if kind.name in KINDS and KINDS[kind.name] is not kind:
        raise ValueError(f"model kind {kind.name!r} is registered twice")
    for collection in kind.collections:
        if collection != GLOBAL and collection not in COLLECTIONS:
            raise ValueError(f"model kind {kind.name!r}: unknown collection {collection!r}")
    KINDS[kind.name] = kind
    return kind
