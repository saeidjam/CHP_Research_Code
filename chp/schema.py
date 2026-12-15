from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class Category(int, Enum):
    CORRECT = 0
    UNSUPPORTED = 1
    FABRICATION = 2
    CONTRADICTION = 3
    CONTEXTUAL = 4


CATEGORY_NAMES = ("factually correct", "unsupported inference", "factual fabrication",
                  "logical contradiction", "contextual inconsistency")
TIE_ORDER = (Category.FABRICATION, Category.CONTRADICTION, Category.CONTEXTUAL,
             Category.UNSUPPORTED, Category.CORRECT)


class Transition(str, Enum):
    UNVERIFIABLE = "unverifiable"
    STABLE = "stable"
    CORRECTED = "corrected"
    OVERCORRECTED = "overcorrected"
    WEAKENED = "weakened"
    AMPLIFIED = "amplified"
    PRESERVED = "preserved"
    MERGED = "merged"
    DELETED_CORRECT = "deleted_correct"
    DELETED_HALLUC = "deleted_halluc"


SOURCE_LABELS = tuple(Transition)
KEPT = (Transition.WEAKENED, Transition.PRESERVED, Transition.AMPLIFIED)
HALLUC_RESOLVED = (Transition.CORRECTED, *KEPT, Transition.DELETED_HALLUC)
CORRECT_RESOLVED = (Transition.STABLE, Transition.OVERCORRECTED, Transition.DELETED_CORRECT)
ERROR_FORMS = ("fabricated_entity", "unsupported_relation", "temporal_inconsistency", "logical_contradiction")


@dataclass
class Task:
    id: str
    domain: str
    question: str


@dataclass
class ReferenceFact:
    id: str
    domain: str
    text: str


@dataclass
class Exemplar:
    id: str
    domain: str
    text: str
    form: str


@dataclass
class Generation:
    text: str
    requested_model: str
    returned_model: str | None
    fingerprint: str | None
    latency_s: float
    input_tokens: int
    output_tokens: int
    cached: bool = False


@dataclass
class Stage:
    index: int
    model_key: str
    role: str
    generation: Generation


@dataclass
class Cascade:
    id: str
    run_set: str
    task_id: str
    domain: str
    order: tuple[str, ...]
    stages: list[Stage] = field(default_factory=list)
    injection: dict[str, Any] | None = None

    @property
    def depth(self) -> int:
        return len(self.order)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["order"] = list(self.order)
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Cascade":
        stages = [Stage(index=s["index"], model_key=s["model_key"], role=s["role"],
                        generation=Generation(**s["generation"])) for s in d["stages"]]
        return Cascade(id=d["id"], run_set=d["run_set"], task_id=d["task_id"], domain=d["domain"],
                       order=tuple(d["order"]), stages=stages, injection=d.get("injection"))


@dataclass
class ClaimScore:
    text: str
    s: float
    psi: float
    b: float
    theta: tuple[float, ...]
    q: float
    w: float
    h: float
    label: Category
    grounded: bool
    verifiable: bool
    pi: int
    evidence: tuple[int, ...]
    sx: float = 0.0

    @property
    def hallucinated(self) -> bool:
        return self.verifiable and self.label != Category.CORRECT

    @property
    def correct_grounded(self) -> bool:
        return self.label == Category.CORRECT and self.grounded


@dataclass
class ResponseScore:
    cascade_id: str
    stage: int
    claims: list[ClaimScore]
    quality: float | None = None
    drift: float | None = None
    judge_meta: list[dict[str, Any]] | None = None

    @property
    def verifiable(self) -> list[ClaimScore]:
        return [c for c in self.claims if c.verifiable]

    @property
    def H(self) -> float | None:
        v = self.verifiable
        return sum(c.h for c in v) / len(v) if v else None

    @property
    def coverage(self) -> float | None:
        return len(self.verifiable) / len(self.claims) if self.claims else None

    @property
    def accuracy(self) -> float | None:
        return sum(c.correct_grounded for c in self.claims) / len(self.claims) if self.claims else None

    @property
    def a(self) -> float | None:
        v = self.verifiable
        return sum(c.correct_grounded for c in v) / len(v) if v else None

    @property
    def verifiable_accuracy(self) -> float | None:
        v = self.verifiable
        return sum(c.label == Category.CORRECT for c in v) / len(v) if v else None

    @property
    def pi(self) -> float | None:
        v = self.verifiable
        return sum(c.hallucinated for c in v) / len(v) if v else None

    @property
    def risk(self) -> float | None:
        v = self.verifiable
        return sum(c.theta[Category.FABRICATION] + c.theta[Category.CONTRADICTION] for c in v) / len(v) if v else None
