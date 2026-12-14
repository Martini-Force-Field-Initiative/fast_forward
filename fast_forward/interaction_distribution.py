import sys
import numpy as np
from fast_forward.bonded_functions import NORMAL_FUNCS
from fast_forward.interaction_types import INTERACTIONS, PS_TO_NS, VS_TYPES
from fast_forward.universe_handler import frame_times


def distribution(series, inter_type, name=""):
    """
    Distribution of the values of an interaction (or of the SASA) in the bins
    defined for its type in :data:`INTERACTIONS`, which are also used for scoring.

    Values outside of the bins are not counted; a warning reports how many.

    Parameters
    ----------
    series : np.ndarray
        values of the interaction, e.g. its time series
    inter_type : str
        interaction type, a key of :data:`INTERACTIONS` with bins
    name : str
        name of the interaction group or molecule, for the warning

    Returns
    -------
    np.ndarray
        (n_bins, 2) columns: bin centre, probability density
    """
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

def interaction_distribution(u, inter_name, pair_idxs, group_name="", prefix="", save=None, parameters=[]):
    # i.e. if inter_type not one of virtual_sitesn, virtual_sites3fd, etc.
    if inter_name not in VS_TYPES:
        inter_type = inter_name
        nframes = u.trajectory.n_frames
        time_series = np.zeros((len(pair_idxs) * nframes))
        for idx, idxs in enumerate(pair_idxs):
            pair_pos = [u.trajectory.coordinate_array[:, pair, :] for pair in idxs]
            time_series[idx*nframes:(idx+1)*nframes] = NORMAL_FUNCS[inter_name](*pair_pos)

        if save:
            save_series("{dir}/{prefix}{name}_{inter_type}.dat".format(dir=save,
                                                                 name=group_name,
                                                                 inter_type=inter_type,
                                                                 prefix=prefix),
                        time_series, inter_type, frame_times(u.trajectory))
        distr = distribution(time_series, inter_type, group_name)
        if save:
            save_distribution("{dir}/{prefix}{name}_{inter_type}_distr.dat".format(dir=save,
                                                                             name=group_name,
                                                                             inter_type=inter_type,
                                                                             prefix=prefix),
                              distr, inter_type)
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
