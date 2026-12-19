"""GUI perception heads (H1-H4), schema, and synthetic desktop transition benchmark."""

from sian.gui.heads import (
    ActionVerifyOutput,
    CandidateScoreOutput,
    CandidateScorerHead,
    ScreenStateHead,
    ScreenStateOutput,
    SianGuiSuite,
    TransitionVerifyHead,
    format_needle_visual_tags,
)
from sian.gui.schema import (
    ACTION_TYPES,
    APP_ARCHETYPES,
    CANDIDATE_ROLES,
    STATE_FLAGS,
    VERIFY_CLASSES,
    ActionType,
)
from sian.gui.synth_env import SynthDesktopSample, SyntheticDesktopDataset, compute_dirty_mask

__all__ = [
    "ACTION_TYPES",
    "APP_ARCHETYPES",
    "ActionType",
    "ActionVerifyOutput",
    "CANDIDATE_ROLES",
    "CandidateScoreOutput",
    "CandidateScorerHead",
    "STATE_FLAGS",
    "ScreenStateHead",
    "ScreenStateOutput",
    "SianGuiSuite",
    "SynthDesktopSample",
    "SyntheticDesktopDataset",
    "TransitionVerifyHead",
    "VERIFY_CLASSES",
    "compute_dirty_mask",
    "format_needle_visual_tags",
]
