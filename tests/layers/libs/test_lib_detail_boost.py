"""libs/detail_boost.py: every mode's lowered sigma at one point of a flow model and of another model
(sigma_max 14.6146: s and p divided by it, hard_var's base and vpsde on the sigmas as they are), hard's
closed forms (flow and other models), eta 0 leaving every mode at the call's sigma, the cap for a flow
model and the formulas with no real answer; where a call sits in the run (schedule points, calls between
them, half-precision sigmas, outside the run); the step range, the run's first call and the weight blend
(on a flow model over the noise-to-signal ratio, never below 0 and never at 1 or over); smooth's bell
over the step range (calls between points, end_step -1); and the flow latent's scale, which gives it the
told sigma's image strength.
"""

import math

import pytest
import torch


@pytest.fixture
def db(bcnodes):
    return bcnodes["libs.detail_boost"]


# A flow model's call at sigma 0.4 after the schedule point 0.5, eta 0.5.
AT_04_AFTER_05 = {
    "hard": 0.3660254037844387,
    "soft": 0.22516254443257336,
    "softer": 0.3997451649725273,
    "soft-linear": 0.3660254037844387,
    "sinusoidal": 0.37288061334554695,
    "eps": 0.3982607066742351,
    "exp": 0.373545369999913,
    "lorentzian": 0.37125643804997577,
    "hard_var": 0.4,  # 0.4 > (sqrt(1 + 4 * 0.5) - 1) / 2: not a late step
    "er4": 0.3970748645020685,
    "vpsde": 0.39687500000000003,
    "smooth": 0.3660254037844387,  # hard's: lowered_sigma gives the bell's peak
}


def test_every_mode_has_a_value(db):
    assert set(AT_04_AFTER_05) == set(db.MODES)
    for mode, expected in AT_04_AFTER_05.items():
        assert db.lowered_sigma(mode, 0.4, 0.5, 0.5, True, 1.0) == pytest.approx(expected, rel=1e-12), mode


# Another model's (sigma_max 14.6146) call at sigma 3 after the schedule point 6, eta 0.5: s 0.2053, p 0.4105.
AT_3_AFTER_6_OTHER = {
    "hard": 2.598076211353316,
    "soft": 1.984313483298443,
    "softer": 2.985377821916005,
    "soft-linear": 3.0,  # ratio 1.10 puts the amount over sigma: no real answer off flow
    "sinusoidal": 2.950633572803542,
    "eps": 2.9881253301737716,
    "exp": 2.1213203435596424,
    "lorentzian": 2.615525923070826,
    "hard_var": 2.8722813232646622,  # a late step: s <= (sqrt(1 + 4p) - 1) / 2 = 0.3127
    "er4": 2.9181161195771304,
    "vpsde": 14.25,
    "smooth": 2.598076211353316,
}


def test_every_mode_on_another_model(db):
    assert set(AT_3_AFTER_6_OTHER) == set(db.MODES)
    for mode, expected in AT_3_AFTER_6_OTHER.items():
        assert db.lowered_sigma(mode, 3.0, 6.0, 0.5, False, 14.6146) == pytest.approx(expected, rel=1e-12), mode


def test_hard_var_and_vpsde_take_the_sigmas_as_they_are(db):
    # hard_var's amount is eta * sqrt(sigma_prev - sigma), not sqrt(p - s) of the sigmas over sigma_max
    assert db.lowered_sigma("hard_var", 3.0, 6.0, 0.5, False, 14.6146) == pytest.approx(
        math.sqrt(3.0 ** 2 - 0.5 ** 2 * (6.0 - 3.0 + 1e-10)), rel=1e-12)
    # vpsde: sigma - eta / 4 * sigma_prev (1 - sigma_prev) (sigma_prev - sigma); a sigma_prev over 1 raises it
    assert db.lowered_sigma("vpsde", 3.0, 6.0, 0.5, False, 14.6146) == pytest.approx(
        3.0 - 0.5 / 4 * 6.0 * (1 - 6.0) * (6.0 - 3.0), rel=1e-12)
    # neither amount depends on sigma_max (at 20 the call is still a late step for hard_var: 0.15 <= 0.2416)
    for mode in ("hard_var", "vpsde"):
        assert (db.lowered_sigma(mode, 3.0, 6.0, 0.5, False, 14.6146)
                == db.lowered_sigma(mode, 3.0, 6.0, 0.5, False, 20.0)), mode


def test_hard_flow_scales_noise_to_signal(db):
    for sigma in (0.95, 0.6, 0.2, 0.05):
        for eta in (0.1, 0.5, 0.9):
            low = db.lowered_sigma("hard", sigma, min(1.0, sigma + 0.1), eta, True, 1.0)
            assert low / (1 - low) == pytest.approx(sigma / (1 - sigma) * math.sqrt(1 - eta ** 2), rel=1e-12)


def test_hard_other_models_scale_sigma(db):
    assert db.lowered_sigma("hard", 3.0, 6.0, 0.5, False, 14.6146) == pytest.approx(2.598076211353316, rel=1e-12)


def test_hard_var_late_step(db):
    assert db.lowered_sigma("hard_var", 0.2, 0.3, 0.5, True, 1.0) == pytest.approx(0.13276734344217328, rel=1e-12)


def test_eta_zero_leaves_every_mode(db):
    for mode in db.MODES:
        assert db.lowered_sigma(mode, 0.4, 0.5, 0.0, True, 1.0) == pytest.approx(0.4, rel=1e-12), mode


def test_flow_cap(db):
    capped = db.lowered_sigma("hard", 0.6, 0.7, 1.0, True, 1.0)
    assert capped == pytest.approx(0.0207720425506497, rel=1e-12)
    assert db.lowered_sigma("hard", 0.6, 0.7, 2.0, True, 1.0) == capped
    # soft-linear's ratio is above 1 on a falling schedule: capped to eta * sigma, hard's own
    assert db.lowered_sigma("soft-linear", 0.6, 0.7, 0.5, True, 1.0) == pytest.approx(
        db.lowered_sigma("hard", 0.6, 0.7, 0.5, True, 1.0), rel=1e-12)


def test_no_real_answer_keeps_sigma(db):
    assert db.lowered_sigma("softer", 0.2, 0.6, 3.0, True, 1.0) == 0.2  # sqrt(1 - 9 * 0.32 / 0.36)
    assert db.lowered_sigma("hard", 3.0, 6.0, 1.5, False, 14.6146) == 3.0  # up over sigma, no cap off flow


def test_unknown_mode(db):
    with pytest.raises(ValueError, match="unknown mode 'nope'"):
        db.lowered_sigma("nope", 0.4, 0.5, 0.5, True, 1.0)


SCHEDULE = [1.0, 0.8, 0.5, 0.2, 0.0]


def test_locate(db):
    assert db.locate(1.0, SCHEDULE) == (0, None)
    assert db.locate(0.9, SCHEDULE) == (0, 1.0)
    assert db.locate(0.8, SCHEDULE) == (1, 1.0)
    assert db.locate(0.65, SCHEDULE) == (1, 0.8)
    assert db.locate(0.2, SCHEDULE) == (3, 0.5)
    assert db.locate(0.1, SCHEDULE) == (3, 0.2)
    # a half-precision latent's sigma is the schedule point it rounds
    half = torch.tensor(SCHEDULE[1], dtype=torch.float16).item()
    assert half != SCHEDULE[1] and db.locate(half, SCHEDULE) == (1, 1.0)
    assert db.locate(1.2, SCHEDULE) is None
    assert db.locate(0.0, SCHEDULE) is None
    # a run that stops before 0 (KSamplerAdvanced, leftover noise): its last point is not a step
    assert db.locate(0.5, [1.0, 0.8, 0.5]) is None


def settings(db, start=3, end=10, weight=1.0):
    return db.Settings(weight=weight, mode="hard", eta=0.5, start_step=start, end_step=end)


def test_step_range(db):
    schedule = [1.0 - i / 20 for i in range(21)]
    told = [db.model_sigma(settings(db), s, schedule, True, 1.0) for s in schedule[:-1]]
    for i, (s, t) in enumerate(zip(schedule, told)):
        if 3 <= i < 10:
            assert t == pytest.approx(db.lowered_sigma("hard", s, schedule[i - 1], 0.5, True, 1.0)) and t < s, i
        else:
            assert t == s, i
    to_end = [db.model_sigma(settings(db, 3, -1), s, schedule, True, 1.0) for s in schedule[:-1]]
    assert all(t == s for t, s in zip(to_end[:3], schedule)) and all(t < s for t, s in zip(to_end[3:], schedule[3:]))


def test_first_call_of_the_run(db):
    # point 0 has nothing before it; a call between points 0 and 1 has point 0
    assert db.model_sigma(settings(db, 0, -1), 1.0, SCHEDULE, True, 1.0) == 1.0
    assert db.model_sigma(settings(db, 0, -1), 0.9, SCHEDULE, True, 1.0) < 0.9


def test_weight_blend_flow(db):
    # the blend runs on the noise-to-signal ratio: 0.5 -> 1, the lowered sigma's ratio 1 * sqrt(1 - 0.25)
    low = db.lowered_sigma("hard", 0.5, 0.8, 0.5, True, 1.0)
    ratio, low_ratio = 1.0, low / (1 - low)
    assert low_ratio == pytest.approx(math.sqrt(0.75), rel=1e-12)
    for weight in (2.0, 1.0, 0.5, -1.0):
        told = ratio + weight * (low_ratio - ratio)
        assert db.model_sigma(settings(db, 0, -1, weight), 0.5, SCHEDULE, True, 1.0) == pytest.approx(told / (1 + told), rel=1e-12)
    assert db.model_sigma(settings(db, 0, -1, -1.0), 0.5, SCHEDULE, True, 1.0) > 0.5


def capped(db, weight):
    # eta 1 on a flow model: the cut is capped, the lowered sigma near 0 (0.9 -> 0.113)
    return db.Settings(weight=weight, mode="hard", eta=1.0, start_step=0, end_step=-1)


def test_weight_blend_flow_stays_below_one(db):
    # on the sigma itself 0.9 - 0.5 * (0.113 - 0.9) would be 1.29: past a flow model's whole range
    for weight in (-0.5, -3.0, -10.0):
        told = db.model_sigma(capped(db, weight), 0.9, [1.0, 0.95, 0.9, 0.0], True, 1.0)
        assert 0.9 < told < 1.0, weight


def test_weight_blend_flow_stops_at_zero(db):
    # a weight past the lowered ratio would take the ratio below 0: the model is told no noise is left
    assert db.model_sigma(capped(db, 2.0), 0.9, [1.0, 0.95, 0.9, 0.0], True, 1.0) == 0.0


def test_weight_blend_other_models(db):
    low = db.lowered_sigma("hard", 3.0, 6.0, 0.5, False, 14.6146)
    other = [14.6146, 6.0, 3.0, 0.0]
    for weight in (2.0, 0.5, -1.0):
        assert db.model_sigma(settings(db, 0, -1, weight), 3.0, other, False, 14.6146) == pytest.approx(3.0 + weight * (low - 3.0), rel=1e-12)


def test_no_real_answer_keeps_sigma_at_any_weight(db):
    # softer at eta 3 has no real answer at 0.2 after 0.5 (sqrt(1 - 9 * 0.84)): the very sigma, whatever the weight
    st = db.Settings(weight=2.0, mode="softer", eta=3.0, start_step=0, end_step=-1)
    assert db.model_sigma(st, 0.2, SCHEDULE, True, 1.0) == 0.2


def smooth(db, start=3, end=10):
    return db.Settings(weight=1.0, mode="smooth", eta=0.5, start_step=start, end_step=end)


def test_smooth_bell_over_the_step_range(db):
    schedule = [1.0 - i / 20 for i in range(21)]
    bell = [math.sin(math.pi * k / 8) ** 2 for k in range(1, 8)]  # 0.15, 0.50, 0.85, 1, 0.85, 0.50, 0.15
    for i, s in enumerate(schedule[:-1]):
        told = db.model_sigma(smooth(db), s, schedule, True, 1.0)
        if 3 <= i < 10:
            expected = db.lowered_sigma("hard", s, schedule[i - 1], 0.5 * bell[i - 3], True, 1.0)
            assert told == pytest.approx(expected, rel=1e-12) and told < s, i
        else:
            assert told == s, i
    # the peak (step 6) is hard's own cut
    assert db.model_sigma(smooth(db), schedule[6], schedule, True, 1.0) == pytest.approx(
        db.model_sigma(settings(db), schedule[6], schedule, True, 1.0), rel=1e-12)


def test_smooth_call_between_points(db):
    # a call midway between points 5 and 6 sits at step 5.5 of the bell: sin^2(pi 3.5 / 8)
    schedule = [1.0 - i / 20 for i in range(21)]
    sigma = (schedule[5] + schedule[6]) / 2
    expected = db.lowered_sigma("hard", sigma, schedule[5], 0.5 * math.sin(math.pi * 3.5 / 8) ** 2, True, 1.0)
    assert db.model_sigma(smooth(db), sigma, schedule, True, 1.0) == pytest.approx(expected, rel=1e-12)


def test_smooth_to_the_end_of_the_run(db):
    # end_step -1: the bell runs over steps 3 to 19 of a 20-step run, its peak midway (step 11)
    schedule = [1.0 - i / 20 for i in range(21)]
    told = [db.model_sigma(smooth(db, 3, -1), s, schedule, True, 1.0) for s in schedule[:-1]]
    cut = [s - t for s, t in zip(schedule, told)]
    assert all(c == 0 for c in cut[:3]) and all(c > 0 for c in cut[3:])
    peak = db.lowered_sigma("hard", schedule[11], schedule[10], 0.5, True, 1.0)
    assert told[11] == pytest.approx(peak, rel=1e-12)


def test_flow_input_scale(db):
    for sigma, told in ((0.6, 0.565), (0.2, 0.178), (0.9, 0.95), (0.5, 0.0)):
        scale = db.flow_input_scale(told, sigma)
        assert scale == pytest.approx((1 - told) / (1 - sigma), rel=1e-12)
        # a flow latent (1 - sigma) x0 + sigma noise, scaled: the image part is the told sigma's (1 - told) x0
        assert (1 - sigma) * scale == pytest.approx(1 - told, rel=1e-12)
    assert db.flow_input_scale(0.4, 0.4) == 1.0
