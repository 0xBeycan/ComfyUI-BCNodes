"""Image Quality Gate on the real server: a flat image has zero entropy and fails; the verdict int drives a Math
Expression the way it would drive a switch; a batch gets a verdict and a badge per frame."""

from _prompt import N

GATE = dict(blur_threshold=0.4, blur_var_threshold=30.0, sharpness_threshold=15.0, noise_threshold=25.0,
            clipping_threshold=0.02, entropy_threshold=5.0)


def gate(batch, shot_type, blur_mode):
    return {
        "1": N("EmptyImage", width=96, height=64, batch_size=batch, color=8355711),
        "2": N("BC_ImageQualityGate", image=["1", 0], shot_type=shot_type, blur_mode=blur_mode, **GATE),
        "3": N("BC_MathExpression", expression="a + 10", a=["2", 1]),
        "4": N("BC_MathExpression", expression="a.width", a=["2", 0]),
    }


def test_a_flat_image_fails_with_a_420_wide_badge_and_is_cached(run_twice):
    first, executed = run_twice(gate(1, "medium", "center-weighted"))
    # flat image -> FAIL (0), badge 420 wide
    assert first.outputs["3"]["value"] == [10] and first.outputs["4"]["value"] == [420]
    # cached on the second queue
    assert executed == []


def test_a_batch_of_3_gives_3_verdicts_and_3_badges_downstream(comfy_server):
    # every frame its own verdict and badge, the nodes below run once per frame
    result = comfy_server.run(gate(3, "custom", "full image"))
    assert result.error is None, result.error
    assert result.outputs["3"]["value"] == [10, 10, 10] and result.outputs["4"]["value"] == [420, 420, 420]
