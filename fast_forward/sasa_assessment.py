"""
Assessment of the SASA of a CG trajectory (``ff_assess -sasa``): the SASA distribution of
every molecule, and of every bead, is scored against the references written by
``ff_map -sasa`` (``<prefix><mol>_sasa_distr.dat``, ``<prefix><mol>_<resid>_<bead>_sasa_distr.dat``).
The beads are matched to those of the reference by their position within the molecule, from
the bead table ``<prefix><mol>_sasa_beads.dat`` of ``ff_map``, and their names are only checked.
"""
from collections import defaultdict
from pathlib import Path
import numpy as np
from fast_forward.interaction_distribution import read_distribution, reference_comparison
from fast_forward.interaction_plots import make_distribution_plot
from fast_forward.report import report_sasa
from fast_forward.sasa import MoleculeSASA, REFERENCE, read_bead_table
from fast_forward.score import compare_distributions


def score_sasa(x, ref_probs, probs, hellinger_weight):
    """
    Score a SASA distribution against its reference, as the bonded interactions.

    Parameters
    ----------
    x : np.ndarray
        (n_bins,) bin centres (nm^2) of both distributions, from :func:`reference_comparison`
    ref_probs : np.ndarray
        (n_bins,) reference probability density
    probs : np.ndarray
        (n_bins,) simulated (CG) probability density
    hellinger_weight : float
        weight of the Hellinger distance in the score

    Returns
    -------
    tuple of float or None
        (Hellinger distance, score, mean reference SASA in nm^2); None if either
        distribution is empty or not finite, or the scores are not finite (e.g. a
        reference without spread)
    """
    for distr in (probs, ref_probs):
        # NaN would compare unequal to 0 and slip into the scores and their mean
        if not (np.all(np.isfinite(distr)) and distr.sum() > 0):
            return None
    h_score, score = compare_distributions(ref_probs, probs, x, [hellinger_weight, 1-hellinger_weight])
    # e.g. a reference in a single bin has no spread, so the mean difference is NaN
    if not (np.isfinite(h_score) and np.isfinite(score)):
        return None
    return h_score, score, np.average(x, weights=ref_probs)


def _missing_reference(molname, file_map, reference_dir, prefix):
    """Warn that the reference SASA of ``molname`` is missing."""
    reference_name = f"{prefix}{molname}_sasa_distr.dat"
    msg = (f"WARNING - No reference SASA for {molname} ({reference_name} in {reference_dir}); "
           f"skipping its SASA. Generate it with 'ff_map -sasa {reference_dir} "
           f"-mols <AA name>:{molname}' to name it after the CG molecule.")
    available = sorted(name for name in file_map if name.endswith('_sasa_distr.dat'))
    if available:
        msg += f" SASA references found: {', '.join(available)}."
    if prefix == "":
        msg += " your prefix is set to the default value: consider changing it to the actual prefix."
    print(msg)


def _listed(items, limit=10):
    more = f" and {len(items) - limit} more" if len(items) > limit else ""
    return ", ".join(items[:limit]) + more


def _reference_beads(mol_sasa, reference_dir):
    """
    The rows of the bead table of the reference matching the beads of ``mol_sasa``, by
    position; None (with a warning) if the table is missing or does not fit.
    """
    molname = mol_sasa.mol_name
    table_file = mol_sasa.file_name("sasa_beads.dat", reference_dir)
    if not table_file.is_file():
        print(f"WARNING - No bead table {table_file} for {molname}; its beads are not assessed. "
              "Rerun 'ff_map -sasa' to write it.")
        return None
    try:
        rows = read_bead_table(table_file)
    except ValueError as err:
        print(f"WARNING - {err}; the beads of {molname} are not assessed.")
        return None
    if len(rows) != len(mol_sasa.beads):
        print(f"WARNING - The CG itp has {len(mol_sasa.beads)} beads for {molname}, but the reference "
              f"({table_file}) has {len(rows)}; the beads are not assessed. They are matched by their "
              "position within the molecule, so the itp and the mapping must have the same beads in "
              "the same order.")
        return None
    renamed = [f"{bead.position}: itp {bead.label}, mapping {row.label}"
               for bead, row in zip(mol_sasa.beads, rows) if bead.label != row.label]
    if renamed:
        print(f"WARNING - The beads of {molname} in the CG itp and in the reference are named differently "
              f"({_listed(renamed)}); they are assessed by their position within the molecule.")
    return rows


def assess_bead_sasa(mol_sasa, reference_dir, hellinger_weight):
    """
    Score the SASA of every bead of ``mol_sasa`` against the bead at the same position
    within the molecule in the reference of ``ff_map -sasa`` (bead table
    ``<prefix><mol>_sasa_beads.dat`` in ``reference_dir``). Without a bead table, or with
    a different number of beads, no bead is assessed; beads that are dummies in the
    reference, or with an empty or invalid distribution, are skipped. Every case is warned
    about. The distribution of every bead with a reference in ``mol_sasa.bead_distributions``
    is replaced by its distribution on the bins it is compared on, as saved by ``-dists``;
    beads without a reference keep their own bins.

    Returns
    -------
    bead_results : dict
        {bead: (Hellinger distance, score, CG mean, reference mean)}, the bead named
        ``<resid>_<atomname>`` as in the CG itp
    plot_data : dict
        {'sasa': {bead: plot entry}}, for :func:`make_distribution_plot`
    """
    bead_results, plot_data = {}, defaultdict(dict)
    rows = _reference_beads(mol_sasa, reference_dir)
    if rows is None:
        return bead_results, plot_data
    molname = mol_sasa.mol_name
    ref_dummies, missing, invalid = [], [], []
    for k, (name, position, series) in enumerate(zip(mol_sasa.bead_names, mol_sasa.bead_positions,
                                                     mol_sasa.bead_series)):
        row = rows[position - 1]
        if row.dummy:
            ref_dummies.append(name)
            continue
        ref_file = Path(reference_dir) / row.file
        if not ref_file.is_file():
            missing.append(f"{name} ({row.file})")
            continue
        x, ref_probs, probs = reference_comparison(read_distribution(ref_file), series, 'sasa',
                                                   f"{molname} {name}")
        mol_sasa.bead_distributions[k] = np.column_stack([x, probs])
        result = score_sasa(x, ref_probs, probs, hellinger_weight)
        if result is None:
            invalid.append(name)
            continue
        h_score, score, ref_mean = result
        bead_results[name] = (h_score, score, series.mean(), ref_mean)
        plot_data["sasa"][name] = {"x": x, "Reference": ref_probs, "Simulated": probs}
    if ref_dummies:
        print(f"WARNING - The bead(s) {_listed(ref_dummies)} of {molname} have a CG SASA, but 'ff_map -sasa' "
              "treated them as dummy beads (all their atoms belong to other beads, or ignored with "
              "-sasa-ignore), so they have no reference; they are not assessed.")
    if missing:
        print(f"WARNING - Reference SASA file(s) listed in the bead table of {molname} not found in "
              f"{reference_dir}: {_listed(missing)}; these beads are not assessed.")
    if invalid:
        print(f"WARNING - Empty or invalid (NaN) SASA distribution for the bead(s) {_listed(invalid)} "
              f"of {molname}; skipping their score.")
    return bead_results, plot_data


def assess_sasa(universe, blocks, file_map, reference_dir, prefix="", hellinger_weight=0.7,
                distribution_data=None, plots=None, plot_data=False, sasa_surface=False,
                sasa_stat=REFERENCE):
    """
    Score the SASA of every molecule type in ``blocks``, and of its beads, against the
    references from ``ff_map -sasa``, plot the distributions and print the report.
    Molecule types without molecules in ``universe`` or without a reference are skipped
    with a warning.

    Parameters
    ----------
    universe : MDAnalysis.Universe
        CG trajectory, with molecule types (tpr)
    blocks : dict
        {molecule name: vermouth.molecule.Block} from the itp files
    file_map : dict
        {file name: path} of the reference distributions
    reference_dir : str
        directory of the references, for the messages
    prefix : str
        common prefix of the file names
    hellinger_weight : float
        weight of the Hellinger distance in the score
    distribution_data : str or None
        directory to save the CG SASA time series and distributions to, also of the surfaces;
        the distributions on the bins they are compared on
    plots : str or None
        directory to save the plots to; no plots if None
    plot_data : bool
        also save the data of the plots
    sasa_surface : bool
        write the CG surface of every molecule type
    sasa_stat : str or float
        statistic choosing the frame of the surface (see :meth:`MoleculeSASA.write_cg_surface`)
    """
    print("INFO - Evaluating SASA")
    h_scores, scores, means, bead_results = {}, {}, {}, {}
    plot_entries = defaultdict(dict)
    for molname, block in blocks.items():
        print(f"INFO - Calculating SASA of {molname}")
        mol_atoms = universe.select_atoms(f"moltype {molname}")
        if mol_atoms.n_atoms == 0:
            print(f"WARNING - No molecules of type {molname} in the trajectory; skipping its SASA.")
            continue
        ref_file = file_map.get(f"{prefix}{molname}_sasa_distr.dat")
        if ref_file is None:
            # e.g. another solute or ions in the itp files: assess the others, as for missing beads
            _missing_reference(molname, file_map, reference_dir, prefix)
            continue

        mol_sasa = MoleculeSASA(mol_atoms, molname, cg=True, prefix=prefix).run()
        mol_sasa.set_cg_beads(block) # the SASA of every bead (without dummies)
        # simulated distribution on the bins of the reference, extended to cover the simulation;
        # also saved with -dists, so that it lines up with the reference
        x, ref_probs, probs = reference_comparison(read_distribution(ref_file), mol_sasa.series, 'sasa', molname)
        mol_sasa.distribution = np.column_stack([x, probs])
        result = score_sasa(x, ref_probs, probs, hellinger_weight)
        if result is None:
            print(f"WARNING - Empty or invalid (NaN) SASA distribution for {molname}; skipping its score.")
        else:
            h_scores[molname], scores[molname], ref_mean = result
            means[molname] = (mol_sasa.series.mean(), ref_mean)
            plot_entries['sasa'][molname] = {"x": x, "Reference": ref_probs, "Simulated": probs}

            if sasa_surface:
                mol_sasa.write_cg_surface(reference_dir=reference_dir, outdir=distribution_data or ".",
                                          statistic=sasa_stat)

        # the beads have their own references: assessed even if the molecule could not be;
        # also puts the bead distributions on the bins they are compared on, for -dists
        beads, bead_plot_data = assess_bead_sasa(mol_sasa, reference_dir, hellinger_weight)
        if beads:
            bead_results[molname] = beads
        if plots and bead_plot_data:
            make_distribution_plot(bead_plot_data, plot_data, name=f'{plots}/sasa_bead_distributions_{molname}',
                                   data_name=f'plot_data_sasa_beads_{molname}.p')
        if distribution_data:
            mol_sasa.save(distribution_data)

    if not (scores or bead_results):
        print("WARNING - No SASA could be assessed.")
        return
    if plots and plot_entries:
        make_distribution_plot(plot_entries, plot_data, name=f'{plots}/sasa_distributions',
                               data_name='plot_data_sasa.p')
    report_sasa(h_scores, scores, means, bead_results)
