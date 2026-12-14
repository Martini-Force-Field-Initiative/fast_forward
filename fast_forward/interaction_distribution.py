import sys
import numpy as np
from fast_forward.bonded_functions import NORMAL_FUNCS
from fast_forward.interaction_types import INTERACTIONS, PS_TO_NS, VS_TYPES
from fast_forward.universe_handler import frame_times


def edges_from_centres(centres):
    """
    Bin edges of a distribution with evenly spaced bins, from its bin centres (the
    first column of a distribution file).

    Raises
    ------
    ValueError
        if there are fewer than two bins or they are not evenly spaced
    """
    centres = np.asarray(centres, dtype=float)
    if len(centres) < 2:
        raise ValueError("A distribution needs at least two bins to know their width.")
    widths = np.diff(centres)
    width = np.median(widths)
    if not (width > 0 and np.allclose(widths, width, rtol=1e-6, atol=0)):
        raise ValueError("The bins of the distribution are not evenly spaced.")
    return np.append(centres - width / 2, centres[-1] + width / 2)

def common_grid(ref_centres, series):
    """
    Bins on which a series is compared with a reference distribution: the bins of the
    reference, extended by bins of the same width until they cover the series, so that
    no value of the series is lost.

    Parameters
    ----------
    ref_centres : np.ndarray
        (n_bins,) bin centres of the reference, evenly spaced
    series : np.ndarray
        values to compare, e.g. a time series; values that are not finite are ignored

    Returns
    -------
    edges : np.ndarray
        bin edges covering the reference and the series
    ref_bins : slice
        the bins of the reference within ``edges``
    """
    edges = edges_from_centres(ref_centres)
    width = edges[1] - edges[0]
    series = series[np.isfinite(np.asarray(series, dtype=float))]
    below = above = 0
    if series.size:
        below = max(0, int(np.ceil((edges[0] - series.min()) / width)))
        above = max(0, int(np.ceil((series.max() - edges[-1]) / width)))
    # integer multiples of the width from the first edge, so the bins stay evenly spaced
    edges = edges[0] + width * np.arange(-below, len(edges) + above)
    return edges, slice(below, below + len(ref_centres))

def distribution(series, inter_type, name="", bins=None):
    """
    Distribution of the values of an interaction (or of the SASA) in ``bins``, by default
    the bins defined for its type in :data:`INTERACTIONS`.

    Values outside of the bins are not counted; a warning reports how many.

    Parameters
    ----------
    series : np.ndarray
        values of the interaction, e.g. its time series
    inter_type : str
        interaction type, a key of :data:`INTERACTIONS` with bins
    name : str
        name of the interaction group or molecule, for the warning
    bins : np.ndarray, optional
        bin edges, e.g. from :func:`common_grid`

    Returns
    -------
    np.ndarray
        (n_bins, 2) columns: bin centre, probability density
    """
    if bins is None:
        bins = INTERACTIONS[inter_type]['bins']
    series = np.asarray(series)
    outside = np.count_nonzero((series < bins[0]) | (series > bins[-1]))
    if outside:
        label = f"{name} {inter_type}" if name else inter_type
        print(f"WARNING - {outside} of {len(series)} values of {label} lie outside of the histogram range "
              f"({bins[0]:g} to {bins[-1]:g}) and are ignored in the distribution.")
    probs, edges = np.histogram(series, density=True, bins=bins)
    center_points = edges[:-1] + np.diff(edges) / 2.
    return np.transpose((center_points, probs))

def save_series(fname, series, inter_type, times, per="occurrence"):
    """
    Save the time series of an interaction (or of the SASA): one row per frame, the
    time first and then one column per occurrence (or molecule, bead, ...), with the
    units in the header, e.g. ``# time [ns]   bonds [Å], one column per occurrence (2)``.

    Parameters
    ----------
    fname : str or Path
        file to write
    series : np.ndarray
        (n_occurrences * n_frames,) values, all frames of the first occurrence, then of
        the second, ..., as the distributions pool them; or (n_occurrences, n_frames)
    inter_type : str
        interaction type, a key of :data:`INTERACTIONS` with a unit
    times : np.ndarray
        (n_frames,) time of every frame (ps, as MDAnalysis gives it); written in ns
    per : str
        what one column is, for the header
    """
    times = np.asarray(times) * PS_TO_NS
    columns = np.asarray(series).reshape(-1, len(times))
    unit = INTERACTIONS[inter_type]['unit']
    header = f"time [ns]   {inter_type} [{unit}], one column per {per} ({len(columns)})"
    np.savetxt(fname, np.column_stack([times, columns.T]), header=header, encoding='utf-8')

def save_distribution(fname, distr, inter_type):
    """
    Save a distribution from :func:`distribution` with the units of its columns in
    the header, e.g. ``# bin centre [Å]   probability density [1/Å]``.
    """
    unit = INTERACTIONS[inter_type]['unit']
    np.savetxt(fname, distr, header=f"bin centre [{unit}]   probability density [1/{unit}]",
               encoding='utf-8')

def interaction_time_series(u, inter_type, pair_idxs):
    """
    Values of an interaction in every frame of the (in-memory) trajectory of ``u``, for
    every occurrence of it: all frames of the first occurrence, then of the second, ...

    Parameters
    ----------
    u : MDAnalysis.Universe
        universe with its trajectory in memory
    inter_type : str
        interaction type, a key of :data:`NORMAL_FUNCS` (not a virtual site)
    pair_idxs : list of np.ndarray
        atom indices of every occurrence of the interaction

    Returns
    -------
    np.ndarray
        (n_occurrences * n_frames,) values
    """
    nframes = u.trajectory.n_frames
    time_series = np.zeros((len(pair_idxs) * nframes))
    for idx, idxs in enumerate(pair_idxs):
        pair_pos = [u.trajectory.coordinate_array[:, pair, :] for pair in idxs]
        time_series[idx*nframes:(idx+1)*nframes] = NORMAL_FUNCS[inter_type](*pair_pos)
    return time_series

def save_interaction(save, prefix, group_name, inter_type, time_series, distr, times):
    """
    Save the time series and the distribution of an interaction to
    ``<save>/<prefix><group_name>_<inter_type>[_distr].dat``.
    """
    stem = f"{save}/{prefix}{group_name}_{inter_type}"
    save_series(f"{stem}.dat", time_series, inter_type, times)
    save_distribution(f"{stem}_distr.dat", distr, inter_type)

def interaction_distribution(u, inter_name, pair_idxs, group_name="", prefix="", save=None, parameters=[],
                             bins=None):
    # i.e. if inter_type not one of virtual_sitesn, virtual_sites3fd, etc.
    if inter_name not in VS_TYPES:
        inter_type = inter_name
        time_series = interaction_time_series(u, inter_type, pair_idxs)
        distr = distribution(time_series, inter_type, group_name, bins=bins)
        if save:
            save_interaction(save, prefix, group_name, inter_type, time_series, distr, frame_times(u.trajectory))
        return distr, inter_type

    else:
        inter_type = INTERACTIONS[inter_name].get('interaction_types').get(parameters[0], None)
        if inter_type is not None:
            vs_fitted = np.zeros((len(pair_idxs), int(INTERACTIONS[inter_name].get('array_shape').get(inter_type))))
            for idx, idxs in enumerate(pair_idxs):
                pair_pos = [u.trajectory.coordinate_array[:, pair, :] for pair in idxs]
                vs_fitted[idx] = NORMAL_FUNCS[inter_type](*pair_pos)
            if save:
                np.savetxt("{prefix}{name}_{inter_type}.dat".format(name=group_name,
                                                                    inter_type=inter_type,
                                                                    prefix=prefix),
                           vs_fitted)
            return vs_fitted, inter_type
        else:
            raise NotImplementedError(f'Virtual site interaction type specified ({inter_name} itp type {parameters[0]})'
                                      f' for interaction group {group_name} is not currently implemented. '
                                      f'Please reconsider topology.')
