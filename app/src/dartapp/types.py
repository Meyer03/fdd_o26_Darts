# Copiado de coach/src/coach/types.py (2026-12-15). Los cambios de fórmula se hacen primero allá.
"""Tipos compartidos de coach/ (plan, sección "Tipos compartidos").

Los nombres, campos y su orden son contrato entre tareas: no se renombran ni se reordenan.
Los dataclasses con campos `np.ndarray` no son comparables con `==` ni hasheables; es esperado.
"""

from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np


@dataclass(frozen=True)
class FrameSample:
    t_capture_ms: int
    width: int
    height: int
    landmarks: np.ndarray  # (33,5) x,y,z,vis,presence crudos


@dataclass(frozen=True)
class ThrowWindow:
    frames: tuple[FrameSample, ...]
    peak_index: int
    trigger: Literal["auto", "manual"]


@dataclass(frozen=True)
class Phases:
    aim_end: int
    backswing_end: int
    release: int
    follow_end: int


@dataclass(frozen=True)
class PoseKey:
    aim: np.ndarray
    backswing: np.ndarray
    release: np.ndarray  # (3,2) hombro,codo,muñeca; hombro=(0,0), escala=brazo superior


@dataclass(frozen=True)
class Impact:
    throw_id: str
    player: str
    detected_t_mono_ms: int
    board_x_mm: float | None
    board_y_mm: float | None
    position_source: Literal["detected", "clicked", "segment_center", "none"]
    sector: str
    points: int
    confidence: float | None


@dataclass(frozen=True)
class ThrowRecord:
    throw_id: str
    player_id: str
    metrics: dict[str, float]
    pose_key: PoseKey
    impact: Impact | None
    marked_good: bool


@dataclass(frozen=True)
class Reference:
    kind: Literal["impacts", "marked", "typical", "none"]
    label: str
    throw_ids: tuple[str, ...]
    median: dict[str, float]
    scale: dict[str, float]
    pose_key: PoseKey | None
    impacts: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Source:
    id: str
    type: Literal["coach", "science", "video"]
    title: str
    url: str


@dataclass(frozen=True)
class Rule:
    id: str
    metric: str
    status: Literal["active", "disputed"]
    observation: str
    suggestion: str
    joint: Literal["elbow", "shoulder"]
    evidence_summary: str
    sources: tuple[Source, ...]


@dataclass(frozen=True)
class RuleResult:
    rule_id: str
    value: float | None
    threshold: float | None
    fired: bool
    evaluated: bool


@dataclass(frozen=True)
class Feedback:
    kind: Literal[
        "no_eval", "collecting", "insufficient", "consistent", "deviation", "rule", "experiment", "corrective"
    ]
    observation: str
    suggestion: str
    label: str
    metric: str | None
    joint: Literal["elbow", "shoulder"] | None
    target_pose: Literal["reference", "own_aim"] | None
    z: dict[str, float | None]
    mode: Literal["general", "hybrid"] | None
    case: str | None
    rule_id: str | None
    rules_evaluated: tuple[RuleResult, ...]
    conflict: bool
    conflict_rules: tuple[str, ...]


class RuleSet(NamedTuple):
    version: int
    hash: str
    rules: tuple[Rule, ...]


class ThrowResult(NamedTuple):
    phases: Phases | None
    gate: tuple[bool, str | None]
    metrics: dict[str, float] | None
    pose_key: PoseKey | None
    reference: Reference
    feedback: Feedback


class Refused(ValueError):
    """Ahora no se puede; el texto es para la persona."""
