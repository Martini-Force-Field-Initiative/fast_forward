import numpy as np
import pytest
import MDAnalysis as mda
from fast_forward.interaction_distribution import (bins_for, common_grid, distribution, read_distribution,
                                                   save_distribution, save_series, interaction_distribution,
                                                   DistributionFileError)
from fast_forward.interaction_types import INTERACTIONS
from fast_forward.universe_handler import frame_times, load_in_memory
from fast_forward.tests.datafiles import GSH_CG_TRAJ, GSH_CG_TPR


@pytest.mark.parametrize('inter_type, mean, std, series_header, distr_header', [
    ('bonds', 3.5, 0.2, '# time [ns]   bonds [Å], one column per occurrence (2)',
     '# bin centre [Å]   probability density [1/Å]'),
    ('angles', 120, 10, '# time [ns]   angles [°], one column per occurrence (2)',
     '# bin centre [°]   probability density [1/°]'),
    ('sasa', 6.0, 0.2, '# time [ns]   sasa [nm²], one column per occurrence (2)',
     '# bin centre [nm²]   probability density [1/nm²]'),
])
def test_saved_files_have_units(tmp_path, inter_type, mean, std, series_header, distr_header):
    n_frames = 50
    times = 100 + 10 * np.arange(n_frames)
    # two occurrences, pooled as interaction_distribution does: all frames of the first, then of the second
    occurrences = np.random.default_rng(1).normal(mean, std, (2, n_frames))
    series = occurrences.ravel()
    distr = distribution(series, inter_type)
    save_series(tmp_path / "series.dat", series, inter_type, times)
    save_distribution(tmp_path / "distr.dat", distr, inter_type)

    # time first, then one column per occurrence
    expected_series = np.column_stack([times / 1000, occurrences.T]) # written in ns
    for fname, header, data in [("series.dat", series_header, expected_series),
                                ("distr.dat", distr_header, distr)]:
        path = tmp_path / fname
        assert path.read_text(encoding='utf-8').splitlines()[0] == header
        # the readers of fast_forward and the tests skip the header
        assert np.allclose(np.loadtxt(path), data)
        assert np.allclose(np.genfromtxt(path), data)


def test_save_series_per(tmp_path):
    save_series(tmp_path / "sasa.dat", np.arange(3.0), 'sasa', np.arange(3), per="molecule")
    header = (tmp_path / "sasa.dat").read_text(encoding='utf-8').splitlines()[0]
    assert header == "# time [ns]   sasa [nm²], one column per molecule (1)"
    assert np.loadtxt(tmp_path / "sasa.dat").shape == (3, 2)


@pytest.mark.parametrize('n_values, times', [(5, np.arange(2)), (2, np.array([]))])
def test_save_series_needs_whole_columns(tmp_path, n_values, times):
    with pytest.raises(ValueError, match="do not fill whole columns"):
        save_series(tmp_path / "series.dat", np.arange(float(n_values)), 'bonds', times)


def test_distribution_warns_about_nan(capsys):
    distr = distribution(np.array([100.0, np.nan, 120.0]), 'angles', 'A_B_C')
    assert "1 of 3 values of A_B_C angles" in capsys.readouterr().out
    assert distr[:, 1].sum() == pytest.approx(1) # 1° bins: only the finite values


def test_in_memory_keeps_start_time(tmp_path):
    """MDAnalysis' in_memory=True counts the time from 0; load_in_memory keeps the time of the trajectory."""
    shifted = tmp_path / "shifted.xtc"
    u = mda.Universe(str(GSH_CG_TPR), str(GSH_CG_TRAJ))
    with mda.Writer(str(shifted), u.atoms.n_atoms) as writer:
        for ts in u.trajectory:
            ts.time += 1000
            writer.write(u.atoms)
    expected = np.array([ts.time for ts in mda.Universe(str(GSH_CG_TPR), str(shifted)).trajectory])
    assert expected[0] == pytest.approx(1000)

    u = load_in_memory(str(GSH_CG_TPR), str(shifted))
    assert np.allclose([ts.time for ts in u.trajectory], expected)
    assert np.allclose(frame_times(u.trajectory), expected)
    # frame_times does not move the trajectory, and does not depend on the current frame
    u.trajectory[3]
    assert np.allclose(frame_times(u.trajectory), expected)
    assert u.trajectory.ts.frame == 3
    # read frame by frame from a trajectory that is not in memory
    assert np.allclose(frame_times(mda.Universe(str(GSH_CG_TPR), str(shifted)).trajectory), expected)


@pytest.mark.parametrize('inter_type, values', [('bonds', [4.7, 4.75, 4.9]),
                                                ('bonds', [3.0, 3.0]), # rigid, e.g. a constraint
                                                ('distances', [12.31, 25.0]),
                                                ('sasa', [5.123, 6.2])])
def test_bins_span_the_values(inter_type, values):
    width = INTERACTIONS[inter_type]['bin_width']
    bins = bins_for(inter_type, np.array(values))
    # integer multiples of the width, so that grids of different runs line up
    assert np.allclose(bins / width, np.round(bins / width))
    assert np.allclose(np.diff(bins), width)
    assert len(bins) >= 3
    # an empty margin on either side of the values: 3 standard deviations for the fitted
    # bonds (and constraints), one bin otherwise
    counts, _ = np.histogram(values, bins=bins)
    assert counts[0] == 0 and counts[-1] == 0 and counts.sum() == len(values)
    margin = max(INTERACTIONS[inter_type].get('empty_margin_std', 0) * np.std(values), width)
    # (not below 0: these values are never negative)
    assert bins[0] <= max(min(values) - margin, 0) + 1e-9 and max(values) + margin - 1e-9 <= bins[-1]
    if 'empty_margin_std' not in INTERACTIONS[inter_type]:
        assert bins[0] >= min(values) - 2 * width and bins[-1] <= max(values) + 2 * width


def test_bins_not_negative():
    bins = bins_for('bonds', np.array([0.004, 0.5]))
    assert bins[0] == 0


def test_bins_without_values():
    assert np.allclose(bins_for('sasa', np.array([np.nan])), [0, 0.01, 0.02])


@pytest.mark.parametrize('inter_type', ['angles', 'dihedrals'])
def test_fixed_bins(inter_type):
    assert bins_for(inter_type, np.array([10.0, 20.0])) is INTERACTIONS[inter_type]['bins']


def test_common_grid_accepts_a_list():
    centres = np.arange(10) * 0.1 + 0.05
    edges, ref_bins = common_grid(centres, [0.3, 1.25])
    assert np.allclose(np.diff(edges), 0.1) and edges[-1] >= 1.25
    assert ref_bins == slice(0, 10)


def test_read_distribution(tmp_path):
    distr = distribution(np.random.default_rng(4).normal(3.0, 0.1, 500), 'bonds')
    save_distribution(tmp_path / "ok.dat", distr, 'bonds')
    assert np.allclose(read_distribution(tmp_path / "ok.dat"), distr)
    # without a header, as written before the units were added
    np.savetxt(tmp_path / "old.dat", distr)
    assert np.allclose(read_distribution(tmp_path / "old.dat"), distr)


@pytest.mark.parametrize('content, message', [
    ("0.05 1.0\n", "at least two bins"),                          # one row
    ("0.05 1.0 2.0\n0.15 1.0 2.0\n", "two columns"),
    ("0.05 1.0\n0.15 1.0\n0.35 1.0\n", "not evenly spaced"),
    ("0.05 1.0\nabc def\n", "could not convert"),
])
def test_read_distribution_invalid(tmp_path, content, message):
    path = tmp_path / "1_A_1_B_distances_distr.dat"
    path.write_text(content)
    with pytest.raises(DistributionFileError, match=message) as err:
        read_distribution(path)
    assert str(path) in str(err.value)


def test_virtual_site_parameters_saved_in_directory(tmp_path, monkeypatch):
    """The fitted parameters of a virtual site are saved in the -dists directory."""
    from MDAnalysis.coordinates.memory import MemoryReader
    rng = np.random.default_rng(5)
    a, b = rng.normal(0, 1, (20, 3)), rng.normal(0, 1, (20, 3)) + 3
    coords = np.stack([0.7 * a + 0.3 * b, a, b], axis=1) # site 0 at 30% from atom 1 to 2
    u = mda.Universe.empty(3, trajectory=True)
    u.load_new(coords, format=MemoryReader)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dists").mkdir()
    fitted, inter_type = interaction_distribution(u, 'virtual_sites2', [np.array([0, 1, 2])], "VS1", "pre_",
                                                  save=str(tmp_path / "dists"), parameters=['1'])
    assert inter_type == 'virtual_sites2'
    assert fitted[0, 0] == pytest.approx(0.3, abs=1e-6)
    assert (tmp_path / "dists" / "pre_VS1_virtual_sites2.dat").is_file()
    assert not (tmp_path / "pre_VS1_virtual_sites2.dat").exists()
