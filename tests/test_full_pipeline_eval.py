"""Full pipeline evaluation env guard (avoids HF downloads in unit tests)."""


def test_full_pipeline_skipped_when_env_set(monkeypatch):
    monkeypatch.setenv("CODE_INTEL_SKIP_FULL_PIPELINE_EVAL", "1")
    from evaluation.full_pipeline import run_full_pipeline_evaluation

    out = run_full_pipeline_evaluation()
    assert out.get("skipped") is True
