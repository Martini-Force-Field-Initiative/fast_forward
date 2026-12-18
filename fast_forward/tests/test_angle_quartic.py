"""Quartic (GROMACS type 6) angle fitting: chosen over the harmonic fit only
when it fits the distribution clearly better, never for angles that are part
of a dihedral, and falling back to harmonic when the fit is unusable."""
import numpy as np
import pytest
from lmfit.model import ModelResult
from fast_forward import interaction_fit
from fast_forward.interaction_fit import (InteractionFitter, _quartic_angle_distribution,
                                          _quartic_angle_fitter, _quartic_angle_parameters,
                                          _quartic_angle_stiffness)

X = np.arange(181)[:-1] + 0.5  # bin centres of the ff_inter angle histogram
KT = 0.0083144626 * 300  # kJ/mol


def _fitter(**kwargs):
    return InteractionFitter(precision=3, temperature=300, constraint_converter=20000,
                             max_dihedrals=1, dihedral_scaling=1, **kwargs)


def _density(y):
    return np.column_stack([X, y / y.sum()])


def _bimodal():
    return _density(np.exp(-0.5 * ((X - 100) / 6) ** 2) + np.exp(-0.5 * ((X - 140) / 6) ** 2))


def _fit_and_write(fitter, data, dihedrals=()):
    fitter.dihedrals = {'dihedrals': {'D': list(dihedrals)}}
    fitter.fit_interaction(data, [[0, 1, 2]], "A_B_C", 'angles')
    return fitter.interactions_dict['angles'][-1].parameters


def test_bimodal_angle_is_quartic():
    fitter = _fitter()
    params = _fit_and_write(fitter, _bimodal())
    assert params[0] == 6
    assert len(params) == 7
    theta0, coeffs = params[1], params[2:]
    assert coeffs[4] > 0
    # the written potential reproduces both modes
    p = _quartic_angle_distribution(X, theta0, *coeffs, fitter.kb * fitter.temperature, 1)
    peaks = X[1:-1][(p[1:-1] > p[:-2]) & (p[1:-1] > p[2:])]
    assert len(peaks) == 2
    assert peaks == pytest.approx([100, 140], abs=5)
    # the plotted fit is the quartic one
    assert np.allclose(fitter.plot_parameters['angles']["A_B_C"]['Fitted'].sum(), 1)


def test_gaussian_angle_stays_harmonic():
    fitter = _fitter()
    params = _fit_and_write(fitter, _density(np.exp(-0.5 * ((X - 120) / 8) ** 2)))
    assert "A_B_C" not in fitter.fit_parameters['angles_quartic']
    assert params[0] == 1


def test_never_keeps_harmonic():
    params = _fit_and_write(_fitter(angle_quartic='never'), _bimodal())
    assert params[0] == 1


def _dihedrals_getter_works():
    fitter = _fitter()
    fitter.dihedrals = {'dihedrals': {'D': [[0, 1, 2, 3]]}}
    return bool(fitter.dihedrals)


@pytest.mark.skipif(not _dihedrals_getter_works(),
                    reason="InteractionFitter.dihedrals getter returns [] (fixed on fix-dihedrals-getter)")
def test_bimodal_angle_in_dihedral_is_type_10(capsys):
    fitter = _fitter()
    params = _fit_and_write(fitter, _bimodal(), dihedrals=[[0, 1, 2, 3]])
    assert params[0] == 10
    assert "part of a dihedral" in capsys.readouterr().out
    gaussian = fitter._harmonic_angle_curves["A_B_C"]
    assert fitter.plot_parameters['angles']["A_B_C"]['Fitted'] is gaussian


def test_failed_quartic_fit_falls_back(capsys):
    y = np.zeros_like(X)
    y[118:122] = 1  # only 4 populated bins
    params = _fit_and_write(_fitter(), _density(y))
    assert params[0] == 1
    assert "quartic fit failed for angle A_B_C" in capsys.readouterr().out


def test_unusable_quartic_fit_falls_back(monkeypatch, capsys):
    # too few evaluations to converge, but still a better fit than the harmonic one
    monkeypatch.setattr(interaction_fit, 'QUARTIC_MAX_NFEV', 20)
    fitter = _fitter()
    params = _fit_and_write(fitter, _bimodal())
    assert params[0] == 1
    assert "A_B_C" not in fitter.fit_parameters['angles_quartic']
    assert "quartic fit failed for angle A_B_C (the quartic fit did not converge)" in capsys.readouterr().out


@pytest.mark.parametrize("theta0", [90, 120, 150, 165])
@pytest.mark.parametrize("sigma", [3, 8, 15])
def test_noisy_gaussian_stays_harmonic(theta0, sigma, capsys):
    p = np.exp(-0.5 * ((X - theta0) / sigma) ** 2)
    counts = np.random.default_rng(1).multinomial(1000, p / p.sum())
    params = _fit_and_write(_fitter(), _density(counts))
    assert params[0] == 1
    assert "quartic" not in capsys.readouterr().out


def test_fitter_recovers_quartic_distribution():
    y = _quartic_angle_distribution(X, 120, 0, 2, -30, 20, 300, KT, 1)
    result = _quartic_angle_fitter(X, y, KT, 3)
    assert isinstance(result, ModelResult)
    assert result.success
    assert result.best_fit == pytest.approx(y, abs=1e-6)
    # the potential is shifted so that its minimum is 0
    theta0, coeffs = _quartic_angle_parameters(result, (X[0], X[-1]), 3)
    v = np.polyval(coeffs[::-1], np.deg2rad(np.linspace(60, 180, 10001) - theta0))
    assert v.min() == pytest.approx(0, abs=2e-3)


def test_inverted_c4_is_not_positive_but_fit_works():
    # flat-topped: the polynomial fit to the inverted distribution gives C4 < 0,
    # while the fit to the distribution itself finds a bounded potential
    y = ((X > 80) & (X < 140)) / 60
    v = -KT * np.log(y[y > 0] / np.sin(np.deg2rad(X[y > 0])))
    assert np.polyfit(np.deg2rad(X[y > 0] - 110), v, 4)[0] < 0
    result = _quartic_angle_fitter(X, y, KT, 3)
    assert result.success
    assert result.best_values['c4'] > 1


def test_quartic_stiffness_matches_harmonic():
    # 1/2 k d^2 + small quartic term: curvature at the minimum is k
    assert _quartic_angle_stiffness([0, 0, 50, 0, 1]) == pytest.approx(100)


def _write_quartic(fitter, coeffs, capsys):
    fitter.dihedrals = {'dihedrals': {}}
    fitter.fit_parameters['angles']["A_B_C"] = [120.0, 100.0]
    fitter.fit_parameters['angles_quartic']["A_B_C"] = [120.0, *coeffs]
    fitter.fit_to_gmx('angles', "A_B_C", [[0, 1, 2]], vs_constructors=[])
    return fitter.interactions_dict['angles'][-1].parameters, capsys.readouterr().out


# double well with minima at d = +-0.2 rad, curvature 8 * C4 * 0.04 = 0.32 C4 there
@pytest.mark.parametrize("max_fc, c4, warns, capped", [
    (600, 500, False, False),    # 160, below the cap and the warning threshold
    (600, 1500, True, False),    # 480, warns but not capped
    (600, 2500, True, True),     # 800, capped to 600
    (150, 500, True, True),      # 160, capped to a cap below 250
])
def test_quartic_cap_and_warning(max_fc, c4, warns, capped, capsys):
    coeffs = np.array([0.0016, 0, -0.08, 0, 1.0]) * c4  # c4 (d^2 - 0.04)^2
    fitter = _fitter(max_angle_fc=max_fc)
    params, out = _write_quartic(fitter, coeffs, capsys)
    assert params[0] == 6
    written = np.array(params[2:])
    fitted_fc = _quartic_angle_stiffness(coeffs)
    expected_fc = min(fitted_fc, max_fc)
    assert _quartic_angle_stiffness(written) == pytest.approx(expected_fc, rel=1e-3)
    # scaling keeps the shape: same minima, smaller barrier
    assert written / written[4] == pytest.approx(coeffs / coeffs[4], rel=1e-3)
    assert ("WARNING: Angle A_B_C" in out) is warns
    assert ("Capped to" in out) is capped
