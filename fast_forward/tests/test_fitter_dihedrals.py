"""InteractionFitter.dihedrals returns the dihedrals set on it, so angles
under a dihedral are recognised (and written as restricted bending)."""
import numpy as np

from fast_forward.interaction_fit import InteractionFitter, _is_part_of_dihedral


def _fitter():
    return InteractionFitter(precision=3, temperature=298, constraint_converter=10000,
                             max_dihedrals=10, dihedral_scaling=1000)


def test_dihedrals_empty_before_set():
    assert _fitter().dihedrals == []


def test_dihedrals_returned_after_set():
    fitter = _fitter()
    groups = {'dihedrals': {'A_B_C_D': [np.array([0, 1, 2, 3])],
                            'B_C_D_E': [np.array([1, 2, 3, 4]), np.array([5, 6, 7, 8])]}}
    fitter.dihedrals = groups
    assert [list(d) for d in fitter.dihedrals] == [[0, 1, 2, 3], [1, 2, 3, 4], [5, 6, 7, 8]]
    assert _is_part_of_dihedral(np.array([2, 3, 4]), fitter.dihedrals)
    assert not _is_part_of_dihedral(np.array([2, 4, 5]), fitter.dihedrals)


def test_dihedrals_empty_group():
    fitter = _fitter()
    fitter.dihedrals = {'dihedrals': {}}
    assert fitter.dihedrals == []
