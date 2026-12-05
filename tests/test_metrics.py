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
    for i in range(2):
        with MetricsLogger(tmp_path, "r", "mock", COMPONENT_NAMES) as log:
            log.begin_episode(f"e{i}", "initial")
            log.end_episode(False, True, "max_steps")
    assert len(read_csv(tmp_path / "episodes.csv")) == 2


def test_resume_rejects_schema_change(tmp_path):
    with MetricsLogger(tmp_path, "r", "mock", COMPONENT_NAMES) as log:
        log.begin_episode("e", "initial")
        log.log_step(0.0, 0, 0, 0.0, {})
        log.end_episode(False, True, "max_steps")
    with pytest.raises(ValueError, match="different schema"):
        MetricsLogger(tmp_path, "r", "mock", ("novelty", "extra_component"))


def test_episode_ids_unique_across_resume(tmp_path):
    with MetricsLogger(tmp_path, "r", "mock", COMPONENT_NAMES) as log:
        log.begin_episode("e0", "initial")
        log.end_episode(False, True, "max_steps")
        with pytest.raises(ValueError):
            log.begin_episode("e0", "initial")
    with MetricsLogger(tmp_path, "r", "mock", COMPONENT_NAMES) as log:
        with pytest.raises(ValueError):
            log.begin_episode("e0", "resume")
    with MetricsLogger(tmp_path, "other_run", "mock", COMPONENT_NAMES) as log:
        log.begin_episode("e0", "initial")  # different run_id: allowed
        log.end_episode(False, True, "max_steps")


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_rewards_rejected(tmp_path, bad):
    with MetricsLogger(tmp_path, "r", "mock", COMPONENT_NAMES) as log:
        log.begin_episode("e", "initial")
        with pytest.raises(ValueError):
            log.log_step(0.0, 0, 0, bad, {})
        with pytest.raises(ValueError):
            log.log_step(0.0, 0, 0, 0.0, {"novelty": bad})


def test_interrupted_episode_is_recorded_on_close(tmp_path):
    log = MetricsLogger(tmp_path, "r", "mock", COMPONENT_NAMES, flush_every=1)
    log.begin_episode("e", "initial")
    log.log_step(0.0, 0, 0, 1.0, {"novelty": 1.0})
    assert len(read_csv(tmp_path / "steps.csv")) == 1  # flushed before close
    log.close()
    (ep,) = read_csv(tmp_path / "episodes.csv")
    assert ep["end_reason"] == "interrupted" and ep["truncated"] == "1"


def test_discounted_return(tmp_path):
    with MetricsLogger(tmp_path, "r", "mock", COMPONENT_NAMES, gamma=0.5) as log:
        log.begin_episode("e", "initial")
        for _ in range(3):
            log.log_step(0.0, 0, 0, 1.0, {})
        row = log.end_episode(False, True, "max_steps")
    assert float(row["return"]) == 3.0 and float(row["discounted_return"]) == pytest.approx(1.75)
