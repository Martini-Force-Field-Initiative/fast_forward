import numpy as np
import pytest
import MDAnalysis as mda
from fast_forward.interaction_distribution import distribution, save_distribution, save_series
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
    # frame_times does not move the trajectory
    u.trajectory[3]
    frame_times(u.trajectory)
    assert u.trajectory.ts.frame == 3
