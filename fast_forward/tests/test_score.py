"""Scoring on the bins of the reference, extended to cover the simulated values."""
import numpy as np
import pytest

from fast_forward.interaction_distribution import common_grid, distribution, edges_from_centres
from fast_forward.interaction_types import INTERACTIONS
from fast_forward.score import calc_score, hellinger, reference_comparison


def _centres(edges):
    return edges[:-1] + np.diff(edges) / 2


@pytest.mark.parametrize('inter_type', ['bonds', 'angles', 'dihedrals', 'distances', 'sasa'])
def test_edges_from_centres(inter_type):
    """The bins of the distribution files are recovered from their centres."""
    bins = INTERACTIONS[inter_type]['bins']
    assert np.allclose(edges_from_centres(_centres(bins)), bins)


@pytest.mark.parametrize('centres', [[1.0], [0.0, 0.1, 0.3], [0.0, 0.0, 0.0]])
def test_edges_from_centres_invalid(centres):
    with pytest.raises(ValueError):
        edges_from_centres(centres)


def test_common_grid_inside():
    """Values within the reference: the bins of the reference."""
    ref_edges = np.arange(20, 41) * 0.1
    edges, ref_bins = common_grid(_centres(ref_edges), np.array([2.05, 3.0, 3.95]))
    assert np.allclose(edges, ref_edges)
    assert ref_bins == slice(0, 20)


def test_common_grid_extended():
    """Values beyond the reference on both sides: whole bins of the same width are added."""
    ref_edges = np.arange(20, 41) * 0.1 # 2.0 to 4.0 Å
    series = np.array([1.75, 3.0, 4.31, np.nan]) # NaN is ignored
    edges, ref_bins = common_grid(_centres(ref_edges), series)
    assert np.allclose(np.diff(edges), 0.1)
    assert edges[0] <= 1.75 < edges[1] and edges[-2] < 4.31 <= edges[-1]
    assert np.allclose(edges, np.arange(17, 45) * 0.1)
    assert np.allclose(edges[ref_bins.start:ref_bins.stop + 1], ref_edges)


def test_reference_comparison_pads_reference():
    ref_edges = np.arange(20, 41) * 0.1
    ref = np.column_stack([_centres(ref_edges), np.linspace(0, 1, 20)])
    series = np.random.default_rng(2).normal(4.0, 0.3, 1000) # half of it beyond the reference
    x, ref_probs, probs = reference_comparison(ref, series)
    edges, ref_bins = common_grid(ref[:, 0], series)
    assert np.allclose(x, _centres(edges))
    # the reference is unchanged in its bins, zero elsewhere
    assert np.allclose(ref_probs[ref_bins], ref[:, 1])
    assert np.count_nonzero(ref_probs) == np.count_nonzero(ref[:, 1])
    # every simulated value is counted
    assert np.sum(probs * np.diff(edges)) == pytest.approx(1)


def test_values_beyond_the_reference_count_against_the_score():
    """
    A simulated bond mostly longer than the reference range (0-7 Å): dropping the values
    outside (the previous behaviour) hides the difference; scoring on the extended bins does not.
    """
    rng = np.random.default_rng(3)
    reference = distribution(rng.normal(6.8, 0.1, 20000), 'bonds')
    simulated = rng.normal(7.0, 0.1, 20000)
    ref_edges = INTERACTIONS['bonds']['bins']

    x, ref_probs, probs = reference_comparison(reference, simulated)
    extended = calc_score(ref_probs, probs, x)

    dropped_probs, _ = np.histogram(simulated, bins=ref_edges, density=True)
    dropped = calc_score(reference[:, 1], dropped_probs, reference[:, 0])
    assert hellinger(ref_probs / ref_probs.sum(), probs / probs.sum()) > \
        hellinger(reference[:, 1] / reference[:, 1].sum(), dropped_probs / dropped_probs.sum())
    assert extended > dropped


def test_calc_score():
    """Weighted sum of the Hellinger distance and the mean difference in units of 2 reference std."""
    centres = np.arange(100) * 0.1 + 0.05
    ref = np.exp(-0.5 * ((centres - 5) / 0.5) ** 2)
    assert calc_score(ref, ref, centres) == 0
    shifted = np.exp(-0.5 * ((centres - 5.2) / 0.5) ** 2)
    h = hellinger(ref / ref.sum(), shifted / shifted.sum())
    std = np.sqrt(np.cov(centres, aweights=ref, bias=True))
    expected = h * 0.7 + min(0.2 / (2 * std), 1) * 0.3
    assert calc_score(ref, shifted, centres) == pytest.approx(expected, abs=0.006)
    # far away: the mean term is capped at 1
    far = np.exp(-0.5 * ((centres - 9) / 0.5) ** 2)
    assert calc_score(ref, far, centres, [0, 1]) == 1
