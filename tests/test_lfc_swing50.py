import numpy as np
import pytest

from envs.lfc.swing50 import Swing50, network, RATINGS, INERTIA


def test_balance_and_electromechanics():
    k, share = network()
    np.testing.assert_allclose(k.sum(axis=0), 0.0, atol=1.0e-9)
    np.testing.assert_allclose(share.sum(axis=0), 1.0, atol=1.0e-12)
    grid = Swing50(0.0001)
    assert grid.advance([0.0, 0.0, 0.0]).coi_hz == pytest.approx(50.0)
    df = grid.advance([18.0, 0.0, 0.0], 0.0001).coi_hz - 50
    assert df / 0.0001 == pytest.approx(-18 * 50 / (2 * sum(INERTIA)), rel=1e-4)
    f = grid.advance([18.0, 0.0, 0.0], 10.0).coi_hz
    assert 50 - f == pytest.approx(18 * 50 / (22 * sum(RATINGS)), rel=1e-3)


def test_time_symmetry_and_port_independence():
    a, b = Swing50(), Swing50()
    for _ in range(100):
        x, y = a.advance([0, 18, 0]), b.advance([0, -18, 0])
        assert x.coi_hz + y.coi_hz == pytest.approx(100.0)
    assert np.ptp(x.machines_hz) > 0
    with pytest.raises(ValueError):
        a.advance([1, 2, 3], 0.021)
    with pytest.raises(ValueError):
        a.advance([1, 2, np.nan])
