"""force_proper_dihedrals / -force-proper: skip the proper-vs-improper
decision and always write stacked proper dihedrals."""
import sys

import numpy as np
import pytest

from fast_forward.interaction_fit import InteractionFitter
from fast_forward.tests.datafiles import (GSH_CG_TPR, GSH_CG_TRAJ, GSH_ITP_INTIIAL,
                                          HAVE_EXAMPLES_DATA, MISSING_EXAMPLES_DATA_REASON)


def _distribution(center_deg, sigma_deg):
    """360 one-degree bins over [-180, 180), periodic Gaussian."""
    x = np.arange(-180, 180) + 0.5
    delta = (x - center_deg + 180) % 360 - 180
    y = np.exp(-0.5 * (delta / sigma_deg) ** 2)
    return np.column_stack([x, y / y.sum()])


def _fit(data, **kwargs):
    fitter = InteractionFitter(precision=3, temperature=310, constraint_converter=10000,
                               max_dihedrals=5, dihedral_scaling=1000, **kwargs)
    fitter._dihedrals_fitter(data, "d")
    return fitter.fit_parameters["dihedrals"]["d"]


def test_force_proper_default_off():
    fitter = InteractionFitter(precision=3, temperature=310, constraint_converter=10000,
                               max_dihedrals=5, dihedral_scaling=1000)
    assert fitter.force_proper_dihedrals is False


def test_narrow_distribution_improper_by_default():
    # proper fits are written as a dict of terms, impropers as [center, k]
    assert isinstance(_fit(_distribution(60, 10)), list)


def test_narrow_distribution_proper_when_forced():
    fitted = _fit(_distribution(60, 10), force_proper_dihedrals=True)
    assert isinstance(fitted, dict)
    assert len(fitted) >= 1
    for k, x0, n in fitted.values():
        assert isinstance(n, int) and n >= 1


def test_multimodal_distribution_unaffected():
    data = (_distribution(-60, 15) + 0.5 * _distribution(60, 15)
            + 1.5 * _distribution(180, 20))
    data[:, 0] = np.arange(-180, 180) + 0.5
    assert _fit(data) == _fit(data, force_proper_dihedrals=True)


@pytest.mark.parametrize("force, expected_calls", [(False, 1), (True, 0)])
def test_gaussian_fit_skipped_when_forced(monkeypatch, force, expected_calls):
    import fast_forward.interaction_fit as itf

    calls = []
    original = itf._gaussian_fitter

    def _counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(itf, "_gaussian_fitter", _counting)
    _fit(_distribution(60, 10), force_proper_dihedrals=force)
    assert len(calls) == expected_calls


class _FitterCreated(Exception):
    pass


@pytest.mark.skipif(not HAVE_EXAMPLES_DATA, reason=MISSING_EXAMPLES_DATA_REASON)
@pytest.mark.parametrize("extra_args, expected", [([], False), (["-force-proper"], True)])
def test_cli_flag_passed_to_fitter(monkeypatch, extra_args, expected):
    from fast_forward.bin import ff_inter

    captured = {}

    def _stub(**kwargs):
        captured.update(kwargs)
        raise _FitterCreated

    monkeypatch.setattr(ff_inter, "InteractionFitter", _stub)
    monkeypatch.setattr(sys, "argv", ["ff_inter", "-f", str(GSH_CG_TRAJ), "-s", str(GSH_CG_TPR),
                                      "-i", str(GSH_ITP_INTIIAL)] + extra_args)
    with pytest.raises(_FitterCreated):
        ff_inter.main()
    assert captured["force_proper_dihedrals"] is expected
