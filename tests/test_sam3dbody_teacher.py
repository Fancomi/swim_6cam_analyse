"""Unit tests for the Official SAM 3D Body Offline Teacher quality gates & SimCC helpers."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "sam3dbody_teacher"))

import generate_teacher_coco as gen


def _valid_dummy_person():
    # Realistic horizontal swimmer inside [100, 100, 300, 180]
    xs = np.linspace(120, 280, 17, dtype=np.float32)
    ys = np.full(17, 140.0, dtype=np.float32)
    k2d = np.stack([xs, ys], axis=-1)
    k3d = np.zeros((17, 3), dtype=np.float32)
    k3d[5] = [0.25, -0.16, 0.0]   # left shoulder
    k3d[6] = [0.25, 0.16, 0.0]    # right shoulder (width = 0.32m)
    k3d[11] = [-0.23, -0.11, 0.0] # left hip
    k3d[12] = [-0.23, 0.11, 0.0]  # right hip (torso len = 0.48m)
    box = (100.0, 100.0, 300.0, 180.0)
    return k2d, k3d, box


def test_quality_gate_accepts_valid_swimmer():
    k2d, k3d, box = _valid_dummy_person()
    ok, reason, meta = gen.evaluate_quality_gate(
        k2d, k3d, box, k2d, box, (5002, 2102), is_raw4k=True
    )
    assert ok and reason == "ok"
    assert meta["n_valid"] == 17
    assert meta["in_box_ratio"] == 1.0


def test_quality_gate_rejects_bad_anatomy():
    k2d, k3d, box = _valid_dummy_person()
    k3d[5] = [0.0, -0.02, 0.0]
    k3d[6] = [0.0, 0.02, 0.0]  # 4cm collapsed shoulder width
    ok, reason, _ = gen.evaluate_quality_gate(
        k2d, k3d, box, k2d, box, (5002, 2102), is_raw4k=True
    )
    assert not ok and reason == "anatomy_3d"


def test_quality_gate_rejects_out_of_box_drift():
    k2d, k3d, box = _valid_dummy_person()
    k2d[:8, 0] += 250.0  # 8 of 17 joints drifted far outside box
    ok, reason, _ = gen.evaluate_quality_gate(
        k2d, k3d, box, k2d, box, (5002, 2102), is_raw4k=True
    )
    assert not ok and reason == "out_of_box"


def test_quality_gate_rejects_too_few_projected_joints():
    k2d, k3d, box = _valid_dummy_person()
    k2d_can = k2d.copy()
    k2d_can[:6] = np.nan  # only 11/17 projected
    ok, reason, _ = gen.evaluate_quality_gate(
        k2d, k3d, box, k2d_can, box, (5002, 2102), is_raw4k=True
    )
    assert not ok and reason == "mesh_proj_or_oob"


def test_mhr70_to_coco17_mapping_length_and_uniqueness():
    assert len(gen.MHR70_TO_COCO17) == 17
    assert len(set(gen.MHR70_TO_COCO17)) == 17
    assert gen.COCO17_NAMES[9] == "left-wrist" and gen.MHR70_TO_COCO17[9] == 62
    assert gen.COCO17_NAMES[10] == "right-wrist" and gen.MHR70_TO_COCO17[10] == 41
