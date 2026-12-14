import numpy as np
from numba import njit, prange
from fast_forward.linalg_functions import vector_angle_degrees, dihedral_angle
from lmfit import create_params, minimize
from fast_forward.interaction_types import ANGSTROM_TO_NM


@njit(parallel=True)
def _fast_pair_dists(arr1, arr2):
    frames = arr1.shape[0]
    pair_dists = np.zeros((frames))
    for fdx in prange(frames):
        diff = arr1[fdx] - arr2[fdx]
        norm = (diff[0] ** 2.0 + diff[1] ** 2.0 + diff[2] ** 2.0) ** 0.5
        pair_dists[fdx] = norm
    return pair_dists


@njit(parallel=True)
def _fast_angle(arr1, arr2, arr3):
    frames = arr1.shape[0]
    angle = np.zeros((frames))
    for fdx in prange(frames):
        diff1 = arr2[fdx] - arr1[fdx]
        diff2 = arr2[fdx] - arr3[fdx]
        angle[fdx] = vector_angle_degrees(diff1, diff2)
    return angle


@njit(parallel=True)
def _fast_dih(arr1, arr2, arr3, arr4):
    frames = arr1.shape[0]
    angle = np.zeros((frames))
    for fdx in prange(frames):
        diff1 = arr1[fdx] - arr2[fdx]
        diff2 = arr3[fdx] - arr2[fdx]
        diff3 = arr3[fdx] - arr4[fdx]
        angle[fdx] = dihedral_angle(diff1, diff2, diff3)
    return angle

def _vs2_func(pars, x, positions):
    vals = pars.valuesdict()
    a = vals['a']

    i, j = positions
    predicted_pos = ((1-a) * i) + (a * j)
    return x - predicted_pos

def _vs2(arr1, arr2, arr3):
    fit_params = create_params(a=1)
    pos_list = [arr2 * ANGSTROM_TO_NM, arr3 * ANGSTROM_TO_NM]
    fit = minimize(_vs2_func, fit_params, args=(arr1 * ANGSTROM_TO_NM, pos_list,))
    ab = np.array([fit.params["a"].value])
    return ab

def _vs2fd_func(pars, x, positions):
    vals = pars.valuesdict()
    a = vals['a']

    i, j = positions

    r_ij = j - i
    r_ij_norm = (r_ij.T / np.linalg.norm(r_ij, axis=1)).T
    predicted_pos = i + (a * r_ij_norm)

    return x - predicted_pos

def _vs2fd(arr1, arr2, arr3):
    fit_params = create_params(a=1)
    pos_list = [arr2 * ANGSTROM_TO_NM, arr3 * ANGSTROM_TO_NM]
    fit = minimize(_vs2fd_func, fit_params, args=(arr1 * ANGSTROM_TO_NM, pos_list,))
    ab = np.array([fit.params["a"].value])
    return ab


def _vs3_func(pars, x, positions):
    vals = pars.valuesdict()
    a = vals['a']
    b = vals['b']

    i, j, k = positions
    predicted_pos = ((1-a-b) * i) + (a * j) + (b * k)
    return x - predicted_pos

def _vs3(arr1, arr2, arr3, arr4):
    fit_params = create_params(a=1, b=1)
    pos_list = [arr2 * ANGSTROM_TO_NM, arr3 * ANGSTROM_TO_NM, arr4 * ANGSTROM_TO_NM]
    fit = minimize(_vs3_func, fit_params, args=(arr1 * ANGSTROM_TO_NM, pos_list,))
    ab = np.array([fit.params["a"].value, fit.params["b"].value])
    return ab

def _vs3fd_func(pars, x, positions):
    vals = pars.valuesdict()
    a = vals['a']
    b = vals['b']

    i, j, k = positions

    r_ij = j - i
    r_jk = k - j
    r_ijk = r_ij + a * r_jk

    r_ijk_norm = (r_ijk.T / np.linalg.norm(r_ijk, axis=1)).T
    r_predicted_vs = i + (b * r_ijk_norm)

    return x - r_predicted_vs


def _vs3fd(arr1, arr2, arr3, arr4):
    fit_params = create_params(a=1, b=1)
    pos_list = [arr2 * ANGSTROM_TO_NM, arr3 * ANGSTROM_TO_NM, arr4 * ANGSTROM_TO_NM]
    fit = minimize(_vs3fd_func, fit_params, args=(arr1 * ANGSTROM_TO_NM, pos_list,))
    ab = np.array([fit.params["a"].value, fit.params["b"].value])
    return ab


def _vs3out_func(pars, x, positions):
    vals = pars.valuesdict()
    a = vals['a']
    b = vals['b']
    c = vals['c']

    i, j, k = positions

    r_ij = j - i
    r_ik = k - i
    r_predicted_vs = i + (a * r_ij) + (b * r_ik) + (c * np.cross(r_ij, r_ik))

    return x - r_predicted_vs


def _vs3out(arr1, arr2, arr3, arr4):
    fit_params = create_params(a=1, b=1, c=1)
    pos_list = [arr2 * ANGSTROM_TO_NM, arr3 * ANGSTROM_TO_NM, arr4 * ANGSTROM_TO_NM]
    fit = minimize(_vs3out_func, fit_params, args=(arr1 * ANGSTROM_TO_NM, pos_list,))
    abc = np.array([fit.params["a"].value, fit.params["b"].value, fit.params["c"].value])

    return abc


def _virtual_sitesn(*args):
    return None


NORMAL_FUNCS = {"angles": _fast_angle,
                "bonds": _fast_pair_dists,
                "constraints": _fast_pair_dists,
                "dihedrals": _fast_dih,
                "virtual_sites2": _vs2,
                "virtual_sites2fd": _vs2fd,
                "virtual_sites3": _vs3,
                "virtual_sites3fd": _vs3fd,
                "virtual_sites3out": _vs3out,
                "virtual_sitesn": _virtual_sitesn,
                "distances": _fast_pair_dists
                }
