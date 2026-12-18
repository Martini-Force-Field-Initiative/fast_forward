"""Scoring on the bins of the reference, extended to cover the simulated values."""
import numpy as np
import pytest

from fast_forward.interaction_distribution import (bins_for, common_grid, distribution, edges_from_centres,
                                                   reference_comparison)
from fast_forward.score import calc_score, compare_distributions, hellinger


def _centres(edges):
    return edges[:-1] + np.diff(edges) / 2


@pytest.mark.parametrize('inter_type, values', [('bonds', [3.1, 4.7]), ('angles', [120]), ('dihedrals', [0]),
                                                ('distances', [2.0, 25.3]), ('sasa', [5.2, 6.1])])
def test_edges_from_centres(inter_type, values):
    """The bins of the distribution files are recovered from their centres."""
    bins = bins_for(inter_type, np.array(values))
    assert np.allclose(edges_from_centres(_centres(bins)), bins)


def test_edges_from_centres_fixed_bins():
    """The fixed bins of reference files from before the bins were taken from the trajectory."""
    for bins in (np.arange(0, 7, 0.01), np.arange(0, 30, 0.05), np.arange(0, 100, 0.01)):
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
    Half of a simulated bond matches the reference, half of it is far longer, beyond the
    reference range: dropping the values outside (the previous behaviour) makes it look
    like a perfect match; scoring on the extended bins does not.
    """
    rng = np.random.default_rng(3)
    reference = distribution(rng.normal(4.0, 0.1, 20000), 'bonds')
    simulated = np.concatenate([rng.normal(4.0, 0.1, 20000), rng.normal(6.0, 0.1, 20000)])
    ref_edges = edges_from_centres(reference[:, 0])
    assert ref_edges[-1] < 5

    x, ref_probs, probs = reference_comparison(reference, simulated)
    extended = calc_score(ref_probs, probs, x)

    dropped_probs, _ = np.histogram(simulated, bins=ref_edges, density=True)
    dropped = calc_score(reference[:, 1], dropped_probs, reference[:, 0])
    assert dropped < 0.1
    assert hellinger(ref_probs / ref_probs.sum(), probs / probs.sum()) > 0.4
    assert extended > 0.5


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


def test_compare_distributions():
    centres = np.arange(10.0)
    ref = np.exp(-(centres - 4) ** 2)
    test = np.exp(-(centres - 5) ** 2)
    h_score, score = compare_distributions(ref, test, centres, [0.5, 0.5])
    assert h_score == hellinger(ref / ref.sum(), test / test.sum())
    assert score == calc_score(ref, test, centres, [0.5, 0.5])


@pytest.mark.parametrize('empty', ['ref', 'test'])
def test_compare_empty_distribution(empty):
    """An empty distribution gives NaN scores, not an error."""
    centres = np.arange(10.0)
    gauss = np.exp(-(centres - 4) ** 2)
    ref, test = (np.zeros(10), gauss) if empty == 'ref' else (gauss, np.zeros(10))
    assert np.isnan(compare_distributions(ref, test, centres)).all()
