import numpy as np
from fast_forward.interaction_distribution import interaction_time_series, common_grid, read_distribution
from fast_forward.itp_to_ag import find_mol_indices
from collections import defaultdict

def hellinger(p,q):
    return np.round(np.sqrt(np.sum(np.power((np.sqrt(p) - np.sqrt(q)),2))) / np.sqrt(2),2)

def std_dev_hist(hist, centres):
    return np.sqrt(np.cov(centres, aweights=hist, bias=True))

def reference_comparison(reference_data, series):
    """
    Histogram ``series`` on the bins of a reference distribution, extended to cover the
    series (see :func:`~fast_forward.interaction_distribution.common_grid`), so that
    simulated values outside of the reference range count against the score instead
    of being dropped. The reference is zero in the added bins.

    Parameters
    ----------
    reference_data : np.ndarray
        (n_bins, 2) reference distribution: bin centre, probability density
    series : np.ndarray
        simulated values, e.g. a time series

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
    ref_probs = np.zeros(len(edges) - 1)
    ref_probs[ref_bins] = reference_data.T[1]
    sim_probs, _ = np.histogram(series, bins=edges, density=True)
    x = edges[:-1] + np.diff(edges) / 2
    return x, ref_probs, sim_probs

def calc_score(ref, test, centres, weights=None):
    '''
    Compute the score between two distributions.
    The score is a weighted sum of the Hellinger distance and the difference in means of the distributions
    normalized by the standard deviation of the reference distribution. If mean is outside of the standard deviation
    of the reference distribution, it is capped at 1.

    Parameters
    ----------
    ref : np.ndarray
        Reference distribution.
    test : np.ndarray
        Test distribution, on the same bins.
    centres : np.ndarray
        Bin centres of both distributions.
    weights : list
        Weights with which to calculate the final score. Should be ordered [Hellinger weight, non-Hellinger weight]

    Returns
    -------
    float
        Score between the two distributions, between [0, 1].
    '''
    if weights is None:
        weights = [0.7, 0.3]

    ref = ref / np.sum(ref) if np.sum(ref) > 0 else ref # normalize distributions
    test = test / np.sum(test) if np.sum(test) > 0 else test

    mean_diff = np.average(centres, weights=ref) - np.average(centres, weights=test)
    mean_diff_norm = mean_diff / (2 * std_dev_hist(ref, centres)) # normalize mean difference by standard deviation of reference distribution
    mean_diff_norm = np.min([np.abs(mean_diff_norm), 1]) # 1 as maximum penalty

    score = hellinger(ref, test) * weights[0] + mean_diff_norm * weights[1] # score is a weighted sum of Hellinger distance and mean difference normalized by standard deviation
    return np.round(score, 2)

def score_matrix(molname, block, universe, file_map: dict, file_prefix: str, hellinger_weight=0.7, include_constraints=False):
    """
    Compute a pairwise distance score matrix by comparing simulated
    distributions from the trajectory with reference distributions
    loaded from disk.

    Parameters
    ----------
    molname : str
        Name of the molecule in the universe.
    block : :class:`~vermouth.molecule.Block`
        Molecule block containing atom definitions and constraints.
    universe : :class:`~MDAnalysis.core.universe.Universe`
        Universe used to compute simulated pairwise distance distributions.
    file_map : dict
        Map of reference file names to their paths.
    file_prefix : str
        Prefix used to construct expected reference filenames.
    hellinger_weight : float
        Optional. Weight for the Hellinger distance contribution.
    include_constraints : bool
        Optional. Whether constrained atom pairs should use normal weights.

    Returns
    -------
    score_matrix : ndarray
        Symmetric matrix of pairwise scores.
    plot_data : dict
        Reference and simulated distributions for plotting.
    """

    plot_data = defaultdict(dict)
    natoms = len(block.nodes)
    score_matrix = np.zeros((natoms, natoms))

    constraints = []
    for constraint in block.interactions['constraints']:
        constraints.append(set(constraint.atoms))

    for node1, name1 in block.nodes(data='atomname'):
        for node2, name2 in list(block.nodes(data='atomname'))[node1+1:]:
            resid1 = block.nodes[node1]['resid']
            resid2 = block.nodes[node2]['resid']
            atoms = np.array([node1, node2])
            group_name = f'{resid1}_{name1}_{resid2}_{name2}' # following the naming convention introduced in ITPInteractionMapper
            indices = find_mol_indices(universe,
                            atoms,
                            molname)
            series = interaction_time_series(universe, 'distances', indices)

            reference_name = f"{file_prefix}{group_name}_distances_distr.dat"
            try:
                ref_file = file_map[reference_name]
            except KeyError:
                msg = f"{reference_name} file not found!"
                if file_prefix == "":
                    msg += (" your prefix is set to the default value: consider changing it to the "
                            "actual prefix.")
                raise FileNotFoundError(msg) from None

            reference_data = read_distribution(ref_file)
            # simulated distribution on the bins of the reference, extended to cover the simulation
            x, ref_probs, probs = reference_comparison(reference_data, series)

            # if the distance is constrained, the mean difference is weighted more
            if {node1, node2} in constraints and not include_constraints:
                weights = [0.2, 0.8] # can be adjusted in the future
            else:
                weights = [hellinger_weight, 1-hellinger_weight]

            # calculate score and populate matrix
            score = calc_score(ref_probs, probs, x, weights)
            score_matrix[node1, node2] = float(score)
            score_matrix[node2, node1] = float(score)
            plot_data['distances'][group_name] = {"x": x,
                                                    "Reference": ref_probs,
                                                    'Simulated': probs}
    return score_matrix, plot_data