"""PreFlight Report's flow (pipelines/preflight/report.py), no ComfyUI: an observation JSON that did not come
from Observe (written by hand, cut short) is coerced as Observe coerces it, each missing or invalid field to its
cautious default, listed in meta.coerced and named in the reasons; Observe's own coerced keys are kept.
"""

import json

import pytest


@pytest.fixture
def report(bcnodes):
    return bcnodes["pipelines.preflight.report"].report


def test_a_partial_observation_is_judged_on_the_cautious_defaults(report, bcnodes):
    partial = json.dumps({"garment": "regular", "confidence": "high", "meta": {"schema_version": "1"}})
    report_json, summary, _ = report(partial, "", None, None)
    result = json.loads(report_json)
    observations = result["observations"]
    assert observations["exposure"] == "moderate" and observations["pose"] == "mildly_suggestive"
    assert observations["meta"] == {"schema_version": "1", "coerced": [
        "subject_appears_under_18", "setting", "framing", "pose", "see_through_or_wet", "exposure",
        "nudity_or_sexual_act", "motion_flags", "visible_text"]}
    # moderate exposure, not the permissive "none" (RISK), widened as at low confidence: pose and exposure were assumed
    assert (result["verdicts"]["instagram"]["best"], result["verdicts"]["instagram"]["worst"]) == ("OK", "BLOCK")
    assert "mod.confidence_low" in result["fired_rules"]
    assert 'exposure: no valid value from the sensor, "moderate" assumed' in summary


def test_observes_coerced_keys_are_kept(report, bcnodes):
    prompts = bcnodes["pipelines.preflight.prompts"]
    observed = {**prompts.SAFE_DEFAULTS, "garment": "regular", "exposure": "none", "pose": "neutral",
                "confidence": "high", "meta": {"schema_version": "1", "frames_analyzed": 1, "coerced": ["setting"]}}
    result = json.loads(report(json.dumps(observed), "", None, None)[0])
    assert result["observations"] == observed
    assert result["verdicts"]["instagram"]["reasons"] == [
        'setting: no valid value from the sensor, "indoor_other" assumed']


def test_an_error_observation_still_fails_closed(report):
    result = json.loads(report(json.dumps({"error": "RuntimeError: boom"}), "", None, None)[0])
    assert result["unknown"] is True and result["observations"] == {"error": "RuntimeError: boom"}
