"""libs/math_expression.py, the evaluator behind Math Expression:

- an integer power, shift or round that would build a number past MAX_INT_BITS stops at once (one C-level
  call ComfyUI's Cancel cannot stop) with a ValueError naming the expression; 2**64 still works;
- a result that is not a finite number, or too large for a FLOAT, stops with a ValueError naming the
  expression, as does a division by zero or a float overflow;
- iif evaluates its condition and only the branch it picks; and / or stop at the first value that decides,
  still giving 1 / 0.
"""

import time

import pytest


@pytest.fixture
def ev(bcnodes):
    lib = bcnodes["libs.math_expression"]

    def evaluate(expression, **inputs):
        return lib.evaluate(expression, inputs, None, None)

    return evaluate


@pytest.mark.parametrize("expression", ["9**9**9", "pow(9, 9**9)", "1 << 10**10", "round(5, -10**9)", "2 ** 100000"])
def test_a_huge_integer_stops_at_once(ev, expression):
    start = time.monotonic()
    with pytest.raises(ValueError, match="Math Expression") as raised:
        ev(expression)
    assert time.monotonic() - start < 1.0
    assert expression in str(raised.value)


def test_ordinary_integers_still_work(ev):
    assert ev("2**64") == 18446744073709551616
    assert ev("(2**2000) // (2**1990)") == 1024
    assert ev("1 << 62") == 4611686018427387904
    assert ev("round(1234, -2)") == 1200
    assert ev("2 ** -2") == 0.25


@pytest.mark.parametrize("expression", ["1e308 * 10", "10**400", "sqrt(10**400)", "1 / 0", "10.0 ** 400",
                                        "float(10**400)"])
def test_no_finite_number_stops(ev, expression):
    with pytest.raises(ValueError, match="Math Expression") as raised:
        ev(expression)
    assert expression in str(raised.value)


def test_iif_runs_only_the_branch_it_picks(ev):
    assert ev("iif(a == 0, 0, 10 / a)", a=0) == 0
    assert ev("iif(a == 0, 0, 10 / a)", a=5) == 2.0
    with pytest.raises(ValueError, match="takes 3"):
        ev("iif(1, 2)")


def test_and_or_stop_at_the_deciding_value(ev):
    assert ev("a != 0 and 10 / a > 1", a=0) == 0
    assert ev("a == 0 or 10 / a > 1", a=0) == 1
    assert ev("a != 0 and 10 / a > 1", a=5) == 1
    assert ev("2 and 3") == 1 and ev("0 or 0") == 0
