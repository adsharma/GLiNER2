"""Public joint information extraction API."""

from __future__ import annotations

from .compiler import compile_schema as compile_schema
from .constraints import (
    AcyclicRelation as AcyclicRelation,
)
from .constraints import (
    EntityOverlapPolicy as EntityOverlapPolicy,
)
from .constraints import (
    InverseRelation as InverseRelation,
)
from .constraints import (
    MaxRelationsPerHead as MaxRelationsPerHead,
)
from .constraints import (
    MaxRelationsPerTail as MaxRelationsPerTail,
)
from .constraints import (
    NoSelfLoops as NoSelfLoops,
)
from .constraints import (
    SymmetricRelation as SymmetricRelation,
)
from .constraints import (
    TypedEndpoints as TypedEndpoints,
)
from .constraints import (
    UniqueRelationPair as UniqueRelationPair,
)
from .constraints import (
    UniqueRelationSlot as UniqueRelationSlot,
)
from .engine import JointIE as JointIE
from .engine import JointIEConfig as JointIEConfig
from .engine import JointIEEngine as JointIEEngine
from .result import JointResult as JointResult
from .schema import JointSchema as JointSchema
from .scoring import RawScorer as RawScorer

__all__ = [
    "AcyclicRelation",
    "EntityOverlapPolicy",
    "InverseRelation",
    "JointIE",
    "JointIEConfig",
    "JointIEEngine",
    "JointResult",
    "JointSchema",
    "MaxRelationsPerHead",
    "MaxRelationsPerTail",
    "NoSelfLoops",
    "RawScorer",
    "SymmetricRelation",
    "TypedEndpoints",
    "UniqueRelationPair",
    "UniqueRelationSlot",
    "compile_schema",
]
