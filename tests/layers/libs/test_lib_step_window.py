"""libs/step_window.py (Krea 2 Sampler's control and style windows):
- step_of: a call at a schedule's sigma belongs to that step, a call between two sigmas (a second-order sampler's) to
  the step whose midpoint-split interval holds it, whatever the schedule's spacing;
- Window: on in steps [first, last); whole when it covers every step; as a bypass schedule, its value inside and 0
  outside; asked outside a sampler run (no schedule), an error;
- CondSwitch: each cond list keeps the conds tagged with the call's tag and the untagged ones, a None list stays
  None, a list left empty stops; the tag function gets the call's sigma and the run's sigmas.
"""

import pytest
import torch


@pytest.fixture
def lib(bcnodes):
    return bcnodes["libs.step_window"]


RUN = [1.0, 0.9, 0.6, 0.2, 0.0]  # four steps, unevenly spaced


def test_step_of(lib):
    assert [lib.step_of(s, RUN) for s in RUN[:-1]] == [0, 1, 2, 3]
    assert [lib.step_of(s, RUN) for s in (0.96, 0.94, 0.76, 0.74, 0.41, 0.39, 0.01)] == [0, 1, 1, 2, 2, 3, 3]


def test_window(lib):
    window = lib.Window(1, 3, 4)
    assert [window.on(s, RUN) for s in RUN[:-1]] == [False, True, True, False]
    assert [window.strength(0.7)(s, RUN) for s in RUN[:-1]] == [0.0, 0.7, 0.7, 0.0]
    assert lib.Window(0, 4, 4).whole and lib.Window(0, 5, 4).whole and not lib.Window(0, 3, 4).whole
    assert not lib.Window(1, 4, 4).whole
    with pytest.raises(RuntimeError, match="outside a sampler run"):
        window.on(0.5, None)


def test_call_sigmas(lib):
    options = {"sigmas": torch.tensor([0.6, 0.6]), "sample_sigmas": torch.tensor(RUN)}
    sigma, run = lib.call_sigmas(options)
    assert sigma == pytest.approx(0.6) and run == pytest.approx(RUN)
    with pytest.raises(RuntimeError, match="outside a sampler run"):
        lib.call_sigmas({"sigmas": torch.tensor([0.6])})


def test_cond_switch(lib):
    seen, asked = [], []

    def tag(sigma, run):
        asked.append((round(sigma, 6), run is not None and len(run)))
        return "a" if sigma > 0.5 else "b"

    switch = lib.CondSwitch("k", tag)
    conds = [[{"k": "a", "n": 1}, {"k": "b", "n": 2}, {"n": 3}], None]
    options = {"transformer_options": {"sample_sigmas": torch.tensor(RUN)}}
    for sigma in (0.9, 0.2):
        switch(lambda model, chosen, *rest: seen.append(chosen), "model", conds, "x", torch.tensor([sigma]), options)
    assert [[c["n"] for c in chosen[0]] for chosen in seen] == [[1, 3], [2, 3]]
    assert [chosen[1] for chosen in seen] == [None, None] and asked == [(0.9, 5), (0.2, 5)]
    with pytest.raises(RuntimeError, match="no conditioning for this step: none of its conds is tagged 'a'"):
        switch(lambda *a: None, "model", [[{"k": "b"}], None], "x", torch.tensor([0.9]), options)
