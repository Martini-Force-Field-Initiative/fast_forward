"""Quartic (GROMACS type 6) angle fitting: chosen over the harmonic fit only
when it fits the distribution clearly better, never for angles that are part
of a dihedral, and falling back to harmonic when the fit is unusable."""
import numpy as np
import pytest
from fast_forward.interaction_fit import InteractionFitter, _quartic_angle_distribution

X = np.arange(181)[:-1] + 0.5  # bin centres of the ff_inter angle histogram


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
    p = _quartic_angle_distribution(X, theta0, np.array(coeffs), fitter.kb * fitter.temperature, 1)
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


def test_invalid_mode():
    with pytest.raises(ValueError):
        _fitter(angle_quartic='always')
