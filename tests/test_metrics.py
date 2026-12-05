import pytest

from cuneural.metrics import MetricsLogger, read_csv
from cuneural.rewards import COMPONENT_NAMES


def test_logger_writes_labelled_rows(tmp_path):
    with MetricsLogger(tmp_path, "run1", "mock", COMPONENT_NAMES) as log:
        log.begin_episode("ep0", reset_reason="initial")
        log.log_step(1.5, 3, 0, 0.25, {"novelty": 0.25})
        log.log_step(1.6, 1, 1, -0.5, {"status_shaping": -0.5}, terminated=True, end_reason="death")
        row = log.end_episode(True, False, "death")
    assert row["steps"] == 2 and float(row["return"]) == pytest.approx(-0.25)
    steps = read_csv(tmp_path / "steps.csv")
    eps = read_csv(tmp_path / "episodes.csv")
    assert [s["data_source"] for s in steps] == ["mock", "mock"]
    assert steps[0]["requested_action"] == "3" and steps[0]["executed_action"] == "0"
    assert steps[1]["r_status_shaping"] == "-0.500000"
    assert eps[0]["end_reason"] == "death" and eps[0]["reset_reason"] == "initial"


def test_logger_rejects_unlabelled_or_unknown(tmp_path):
    with pytest.raises(ValueError):
        MetricsLogger(tmp_path, "r", "simulated", COMPONENT_NAMES)
    with MetricsLogger(tmp_path, "r", "actual", COMPONENT_NAMES) as log:
        with pytest.raises(RuntimeError):
            log.log_step(0.0, 0, 0, 0.0, {})
        log.begin_episode("e", "initial")
        with pytest.raises(KeyError):
            log.log_step(0.0, 0, 0, 0.0, {"invented_bonus": 1.0})


def test_logger_appends_without_duplicate_header(tmp_path):
    for _ in range(2):
        with MetricsLogger(tmp_path, "r", "mock", COMPONENT_NAMES) as log:
            log.begin_episode("e", "initial")
            log.end_episode(False, True, "max_steps")
    assert len(read_csv(tmp_path / "episodes.csv")) == 2
