"""Shared configuration for the paper-evaluation pipeline."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DATA_EVAL_ROOT = REPO_ROOT / "data/SketchIntent-292"

ANNOTATION_LABELS = frozenset({"D", "E", "J", "R", "S", "T"})

# The model rows of the Sec. 5 table: the paper's three models as unpacked from
# model_outputs.zip.  Each root mirrors data/SketchIntent-292 (batches 0-11 holding
# <sketch_id>.py); point a label at another directory to score your own run.
MODEL_OUTPUT_ROOTS = {
    "base": REPO_ROOT / "model_outputs" / "pretrained",
    "solver_rl": REPO_ROOT / "model_outputs" / "rloo_solver_rl_coeff1.0_step_70000",
    "ours": REPO_ROOT / "model_outputs" / "rloo_solver_motion_dimrelalign_step_70000",
}

DIMENSIONAL_DISPLAY_TYPES = {
    "Distance",
    "DistanceX",
    "DistanceY",
    "Length",
    "Angle",
    "Diameter",
    "Radius",
}

BASE_POLICY = "canonical_solid"


def data_root() -> Path:
    """Return the canonical completed evaluation dataset root."""
    return DATA_EVAL_ROOT


def model_specs() -> list[tuple[str, str]]:
    """Return configured model prediction roots for build_file_bundle."""
    return [(label, str(path)) for label, path in MODEL_OUTPUT_ROOTS.items()]


def missing_model_roots() -> dict[str, Path]:
    """Return configured model roots that do not currently exist."""
    return {label: path for label, path in MODEL_OUTPUT_ROOTS.items() if not path.exists()}
