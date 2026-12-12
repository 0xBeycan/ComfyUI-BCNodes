"""Sensor noise (libs/camera/noise.py): a and b from full well, base ISO and read noise; the read-noise table in
log-log; the measured Bayer factors; a noise-free pass returns its input; the variance in camera space is
k^2 (a x + b) / f^2 (checked through the camera matrix on a flat grey frame); a merge of N frames divides it by N;
digital gain raises it; the demosaic correlation fades from f = 1 to f = 2; the same seed gives the same noise."""

import math

import pytest
import torch


@pytest.fixture
def nz(bcnodes):
    return bcnodes["libs.camera.noise"]


def test_noise_ab_and_read_noise_table(nz):
    a, b = nz.noise_ab(10000, 100, [[100, 4.0], [1600, 1.0]], 400)
    assert a == pytest.approx(400 / (10000 * 100)) and b == pytest.approx((2.0 / 2500) ** 2)  # RN 2 e- at ISO 400
    assert nz.read_noise([[100, 4.0], [1600, 1.0]], 50) == 4.0 and nz.read_noise([[100, 4.0], [1600, 1.0]], 6400) == 1.0
    assert nz.noise_ab(10000, 100, [[100, 4.0]], 50)[0] == pytest.approx(1e-4)  # below base: the full well


def test_bayer_factor_table_and_view_scale(nz):
    assert nz.bayer_factor(2.0) == pytest.approx((1.25, 1.09, 1.25))
    assert nz.bayer_factor(2.45)[1] == pytest.approx(1.14, abs=0.01) and nz.bayer_factor(2.45)[0] == pytest.approx(1.36, abs=0.02)
    assert nz.bayer_factor(1.0) == (1.0, 1.0, 1.0) and nz.bayer_factor(10.0) == pytest.approx((1.75, 1.31, 1.75))
    assert nz.view_scale(12, 1000, 1500) == pytest.approx(math.sqrt(8)) and nz.view_scale(1, 2000, 2000) == 1.0


def test_no_noise_returns_the_input(nz):
    lin = torch.rand(3, 16, 20, generator=torch.Generator().manual_seed(1))
    out = nz.sensor_noise(lin, 0.0, 0.0, 3.0, 0.0, torch.Generator().manual_seed(0))
    assert torch.allclose(out, lin, atol=1e-5)


def _cam_variance(nz, out, f, a, b, x):
    """The variance of each output channel predicted through the camera matrix from cam-space variances."""
    m = torch.tensor(nz.CAM_TO_SRGB, dtype=torch.float64)
    wb = torch.tensor(nz.WB_GAINS, dtype=torch.float64)
    cam = torch.linalg.solve(m, torch.full((3,), x, dtype=torch.float64)) / wb
    k = torch.tensor(nz.bayer_factor(f), dtype=torch.float64)
    var_cam = k ** 2 * (a * cam + b) / f ** 2
    return ((m * wb) ** 2 @ var_cam).float()


@pytest.mark.parametrize("f", [2.0, 4.0])
def test_variance_is_a_x_plus_b_over_f(nz, f):
    a, b, x = 2e-3, 1e-5, 0.2
    lin = torch.full((3, 256, 256), x)
    out = nz.sensor_noise(lin, a, b, f, 0.0, torch.Generator().manual_seed(0))
    measured = out.flatten(1).var(dim=1)
    assert torch.allclose(measured, _cam_variance(nz, out, f, a, b, x), rtol=0.06)


def test_demosaic_correlation_fades_toward_f_2(nz):
    # full at f = 1, gone by f = 2 (a CCD frame at f = 1.73 measured lag-1 0.37, not the full blur's 0.62)
    lin = torch.full((3, 128, 128), 0.2)
    def lag1(f):
        n = nz.sensor_noise(lin, 2e-3, 1e-5, f, 0.0, torch.Generator().manual_seed(0))[1] - 0.2
        return float((n[:, 1:] * n[:, :-1]).mean() / (n * n).mean())
    full, mid, near2 = lag1(1.0), lag1(1.5), lag1(1.9)
    assert full > 0.4 and mid == pytest.approx(full / 2, abs=0.05) and near2 < 0.1


def test_frames_and_digital_gain(nz):
    lin = torch.full((3, 128, 128), 0.2)
    g = lambda: torch.Generator().manual_seed(3)
    one = nz.sensor_noise(lin, 2e-3, 1e-5, 2.0, 0.0, g()).var()
    four = nz.sensor_noise(lin, 2e-3 / 4, 1e-5 / 4, 2.0, 0.0, g()).var()
    assert four / one == pytest.approx(0.25, rel=0.02)
    gained = nz.sensor_noise(lin, 2e-3, 1e-5, 2.0, 0.0, g(), under_ev=2.0)
    assert gained.mean() == pytest.approx(0.2, abs=0.01) and gained.var() > 3 * one


def test_row_noise_and_seed(nz):
    lin = torch.full((3, 64, 64), 0.1)
    a = nz.sensor_noise(lin, 1e-3, 1e-4, 2.0, 0.5, torch.Generator().manual_seed(5))
    b = nz.sensor_noise(lin, 1e-3, 1e-4, 2.0, 0.5, torch.Generator().manual_seed(5))
    assert torch.equal(a, b)
    assert not torch.equal(a, nz.sensor_noise(lin, 1e-3, 1e-4, 2.0, 0.5, torch.Generator().manual_seed(6)))
