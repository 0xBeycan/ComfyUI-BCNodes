"""Auto Model Downloader on the real server: it answers IS_CHANGED with NaN on purpose (whether a file exists is
decided on disk, not by the inputs), so it runs on every queue; it has no outputs, so nothing below it is dragged
along."""

from _prompt import N


def test_auto_model_downloader_runs_every_queue_by_design(run_twice):
    _, executed = run_twice({"1": N("BC_AutoModelDownloader", entries="[]")})
    assert executed == ["1"]
