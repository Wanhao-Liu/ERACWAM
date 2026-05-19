import pathlib
import sys

import numpy as np


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from open_loop.ercp_open_loop_rpm_atc import (  # noqa: E402
    aggregate_executed_predictions,
    build_metrics_payload,
    build_prediction_payload,
    default_output_dir,
)


def test_aggregate_executed_predictions_applies_causal_mean_atc_on_overlap():
    chunk_predictions = [
        np.asarray([[10.0], [20.0], [30.0], [40.0]], dtype=np.float32),
        np.asarray([[100.0], [200.0], [300.0], [400.0]], dtype=np.float32),
    ]
    chunk_start_steps = [0, 2]
    executed_steps_per_chunk = [2, 2]

    raw_pred, atc_pred, support_count = aggregate_executed_predictions(
        chunk_predictions=chunk_predictions,
        chunk_start_steps=chunk_start_steps,
        executed_steps_per_chunk=executed_steps_per_chunk,
        use_atc=True,
    )

    np.testing.assert_allclose(raw_pred, [[10.0], [20.0], [100.0], [200.0]], atol=1e-6)
    np.testing.assert_allclose(atc_pred, [[10.0], [20.0], [65.0], [120.0]], atol=1e-6)
    np.testing.assert_array_equal(support_count, [1, 1, 2, 2])


def test_aggregate_executed_predictions_is_noop_when_chunks_do_not_overlap():
    chunk_predictions = [
        np.asarray([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32),
        np.asarray([[5.0], [6.0], [7.0], [8.0]], dtype=np.float32),
    ]
    chunk_start_steps = [0, 4]
    executed_steps_per_chunk = [4, 4]

    raw_pred, atc_pred, support_count = aggregate_executed_predictions(
        chunk_predictions=chunk_predictions,
        chunk_start_steps=chunk_start_steps,
        executed_steps_per_chunk=executed_steps_per_chunk,
        use_atc=True,
    )

    np.testing.assert_allclose(atc_pred, raw_pred, atol=1e-6)
    np.testing.assert_array_equal(support_count, np.ones(8, dtype=np.int64))


def test_build_metrics_and_prediction_payload_include_raw_and_atc_outputs():
    gt = np.asarray([[0.0], [0.0], [30.0], [30.0]], dtype=np.float32)
    raw_pred = np.asarray([[0.0], [0.0], [100.0], [200.0]], dtype=np.float32)
    atc_pred = np.asarray([[0.0], [0.0], [65.0], [120.0]], dtype=np.float32)
    support_count = np.asarray([1, 1, 2, 2], dtype=np.int64)

    metrics = build_metrics_payload(
        checkpoint_path=pathlib.Path("/tmp/checkpoint.pt"),
        stats_path=pathlib.Path("/tmp/dataset_stats.json"),
        episode_id=7,
        execution_horizon=2,
        num_inference_steps=10,
        num_chunks=2,
        action_horizon=4,
        infer_times_ms=[12.0, 18.0],
        gt_action_arr=gt,
        pred_action_arr=atc_pred,
        action_labels=["m2_target_rpm"],
        use_atc=True,
        raw_pred_action_arr=raw_pred,
        atc_support_count=support_count,
    )

    assert metrics["atc_enabled"] is True
    assert metrics["atc_mode"] == "causal_mean"
    assert metrics["action_horizon"] == 4
    assert metrics["mean_atc_support_count"] == 1.5
    assert metrics["max_atc_support_count"] == 2
    assert metrics["action_l1"] == 31.25
    assert metrics["raw_action_l1"] == 60.0
    assert metrics["per_dim_action_l1"]["m2_target_rpm"] == 31.25
    assert metrics["raw_per_dim_action_l1"]["m2_target_rpm"] == 60.0

    payload = build_prediction_payload(
        pred_action_arr=atc_pred,
        gt_action_arr=gt,
        chunk_starts_arr=np.asarray([0, 2], dtype=np.int64),
        infer_times_ms=np.asarray([12.0, 18.0], dtype=np.float32),
        use_atc=True,
        raw_pred_action_arr=raw_pred,
        atc_support_count=support_count,
    )

    assert set(payload.keys()) == {
        "pred_action",
        "pred_action_raw",
        "pred_action_atc",
        "gt_action",
        "chunk_starts",
        "infer_times_ms",
        "atc_support_count",
    }
    np.testing.assert_allclose(payload["pred_action"], atc_pred, atol=1e-6)


def test_default_output_dir_adds_atc_suffix_when_enabled():
    checkpoint = pathlib.Path("/tmp/run/checkpoints/weights/step_000100.pt")

    output_dir = default_output_dir(
        checkpoint=checkpoint,
        episode_id=3,
        execution_horizon=8,
        num_inference_steps=10,
        use_atc=True,
    )

    assert output_dir.name.endswith("step_000100_atc-mean")
