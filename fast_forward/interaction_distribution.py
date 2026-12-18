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
    centres = np.atleast_1d(np.asarray(centres, dtype=float))
    if len(centres) < 2:
        raise ValueError("A distribution needs at least two bins to know their width.")
    widths = np.diff(centres)
    width = np.median(widths)
    if not (width > 0 and np.allclose(widths, width, rtol=1e-6, atol=0)):
        raise ValueError("The bins of the distribution are not evenly spaced.")
    return np.append(centres - width / 2, centres[-1] + width / 2)

class DistributionFileError(ValueError):
    """A distribution file that cannot be read or has unusable bins."""

def read_distribution(path):
    """
    Read a distribution file as written by :func:`save_distribution` (bin centre,
    probability density; the header and other ``#`` lines are skipped), e.g. a reference.

    Raises
    ------
    DistributionFileError
        naming the file, if it cannot be read, does not have two columns, or its bins
        are not evenly spaced (see :func:`edges_from_centres`)
    """
    try:
        data = np.loadtxt(path, ndmin=2)
        if data.shape[1] != 2:
            raise ValueError(f"expected two columns (bin centre, probability density), found {data.shape[1]}")
        edges_from_centres(data[:, 0])
    except ValueError as err:
        raise DistributionFileError(f"{path}: {err}") from None
    return data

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
    series = np.asarray(series, dtype=float)
    series = series[np.isfinite(series)]
    below = above = 0
    if series.size:
        below = max(0, int(np.ceil((edges[0] - series.min()) / width)))
        above = max(0, int(np.ceil((series.max() - edges[-1]) / width)))
    # integer multiples of the width from the first edge, so the bins stay evenly spaced
    edges = edges[0] + width * np.arange(-below, len(edges) + above)
    return edges, slice(below, below + len(ref_centres))

def bins_for(inter_type, series):
    """
    Bin edges for the distribution of ``series``: the fixed ``bins`` of ``inter_type`` in
    :data:`INTERACTIONS` (angles, dihedrals), else bins of its ``bin_width`` spanning the
    values, with an empty margin on either side: ``empty_margin_std`` standard deviations
    of the values for the fitted bonds and constraints (see
    :data:`~fast_forward.interaction_types.EMPTY_MARGIN_STD`), and at least one bin.

    The edges are integer multiples of the width, so the bins of different
    distributions of a type line up (see :func:`common_grid`). These types (distances,
    SASA) are never negative, so the bins start at 0 at the lowest.

    Parameters
    ----------
    inter_type : str
        interaction type, a key of :data:`INTERACTIONS`
    series : np.ndarray
        values of the interaction; values that are not finite are ignored

    Returns
    -------
    np.ndarray
        bin edges, at least three (two bins)
    """
    spec = INTERACTIONS[inter_type]
    if 'bins' in spec:
        return spec['bins']
    width = spec['bin_width']
    series = np.asarray(series, dtype=float)
    series = series[np.isfinite(series)]
    if series.size == 0:
        return width * np.arange(3)
    low, high = series.min(), series.max()
    margin = max(1, int(np.ceil(spec.get('empty_margin_std', 0) * series.std() / width)))
    first = int(np.floor(low / width)) - margin
    last = int(np.floor(high / width)) + 1 + margin
    # value / width and index * width round differently: check the empty bins on the edges
    if width * (first + 1) > low:
        first -= 1
    if width * (last - 1) <= high:
        last += 1
    return width * np.arange(max(first, 0), last + 1)

def distribution(series, inter_type, name="", bins=None):
    """
    Distribution of the values of an interaction (or of the SASA) in ``bins``, by default
    those of :func:`bins_for`: fixed for angles and dihedrals, else spanning the values.

    Values outside of fixed or given bins, and values that are not finite (NaN), are not
    counted; a warning reports how many.

    Parameters
    ----------
    series : np.ndarray
        values of the interaction, e.g. its time series
    inter_type : str
        interaction type, a key of :data:`INTERACTIONS`
    name : str
        name of the interaction group or molecule, for the warning
    bins : np.ndarray, optional
        bin edges, e.g. from :func:`common_grid`

    Returns
    -------
    np.ndarray
        (n_bins, 2) columns: bin centre, probability density
    """
    series = np.asarray(series)
    if bins is None:
        bins = bins_for(inter_type, series)
    # NaN fails both comparisons, so count what is inside: np.histogram drops the rest
    outside = series.size - np.count_nonzero((series >= bins[0]) & (series <= bins[-1]))
    if outside:
        label = f"{name} {inter_type}" if name else inter_type
        print(f"WARNING - {outside} of {series.size} values of {label} lie outside of the histogram range "
              f"({bins[0]:g} to {bins[-1]:g}) or are not finite, and are ignored in the distribution.")
    probs, edges = np.histogram(series, density=True, bins=bins)
    center_points = edges[:-1] + np.diff(edges) / 2.
    return np.transpose((center_points, probs))

def reference_comparison(reference_data, series, inter_type="", name=""):
    """
    Distribution of ``series`` on the bins of a reference distribution, extended to cover
    the series (see :func:`common_grid`), so that simulated values outside of the
    reference range count against the score instead of being dropped. The reference is
    zero in the added bins.

    Parameters
    ----------
    reference_data : np.ndarray
        (n_bins, 2) reference distribution: bin centre, probability density
    series : np.ndarray
        simulated values, e.g. a time series
    inter_type, name : str
        interaction type and name of the interaction group or molecule, for the warning
        about values that are not finite (see :func:`distribution`)

    Returns
    -------
    x : np.ndarray
        bin centres of the common bins
    ref_probs : np.ndarray
        reference probability density on these bins
    sim_probs : np.ndarray
        simulated probability density on these bins
    """
    edges, ref_bins = common_grid(reference_data.T[0], series)
    x, sim_probs = distribution(series, inter_type, name, bins=edges).T
    ref_probs = np.zeros(len(x))
    ref_probs[ref_bins] = reference_data.T[1]
    return x, ref_probs, sim_probs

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

    Raises
    ------
    ValueError
        if there are no frames, or the number of values is not a multiple of the
        number of frames
    """
    times = np.asarray(times) * PS_TO_NS
    series = np.asarray(series)
    if len(times) == 0 or series.size % len(times):
        raise ValueError(f"Cannot write the {inter_type} time series to {fname}: {series.size} values "
                         f"do not fill whole columns of {len(times)} frames.")
    columns = series.reshape(-1, len(times))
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

def interaction_distribution(u, inter_name, pair_idxs, group_name="", prefix="", save=None, parameters=None,
                             bins=None):
    """
    Distribution of an interaction over the trajectory of ``u`` or, for virtual sites,
    their fitted construction parameters.

    Parameters
    ----------
    u : MDAnalysis.Universe
        universe with its trajectory in memory
    inter_name : str
        interaction type, a key of :data:`INTERACTIONS`
    pair_idxs : list of np.ndarray
        atom indices of every occurrence of the interaction
    group_name : str
        name of the interaction group, for the file names and warnings
    prefix : str
        common prefix of the file names
    save : str or None
        directory to save the time series and distribution (or the virtual site
        parameters) to; nothing is saved if None
    parameters : list
        parameters of the interaction in the itp; for virtual sites the first is the
        function type
    bins : np.ndarray, optional
        bin edges; by default those of :func:`bins_for`

    Returns
    -------
    tuple
        (distribution, interaction type): the (n_bins, 2) distribution (bin centre,
        probability density), or for virtual sites the (n_occurrences, n_parameters)
        fitted parameters and their function type, e.g. ``virtual_sites3fd``
    """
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
                np.savetxt(f"{save}/{prefix}{group_name}_{inter_type}.dat", vs_fitted)
            return vs_fitted, inter_type
        else:
            raise NotImplementedError(f'Virtual site interaction type specified ({inter_name} itp type {parameters[0]})'
                                      f' for interaction group {group_name} is not currently implemented. '
                                      f'Please reconsider topology.')
