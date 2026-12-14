#!/usr/bin/env python3

# Copyright 2020 University of Groningen
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Main exe for computing interactions.
"""
import argparse
import vermouth.forcefield
import sys
from tqdm import tqdm
import fast_forward
from fast_forward.itp_to_ag import ITPInteractionMapper
from fast_forward.itp_parser_sub import read_itp, guess_interactions
from fast_forward.interaction_fit import InteractionFitter
from fast_forward.interactions_to_itp import itp_writer
from fast_forward.interaction_distribution import interaction_distribution
from fast_forward.universe_handler import load_in_memory
from fast_forward.interaction_types import RECOGNISED_INTERACTIONS, VS_TYPES
from fast_forward.interaction_plots import make_distribution_plot
from fast_forward.virtual_site_mass import mass_redistribution
from fast_forward.interaction_finalising import interaction_finalising
from fast_forward.constraint_coupling import report_constraint_coupling

from vermouth.file_writer import DeferredFileWriter

VERSION = 'fast_forward version {}'.format(fast_forward.__version__)

def virtualsite_atoms(block):
    """

    Parameters
    ----------
    block: vermouth.molecule.block

    Returns
    -------
    constructors: list
        indices in block which are virtual sites
    """

    constructors = []
    for interaction_type in VS_TYPES:
        if block.interactions.get(interaction_type):
            for interaction in block.interactions[interaction_type]:
                constructors.append(interaction.atoms[0])
    return constructors


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,)
    parser.add_argument('-f', type=str, dest="trajfile", help="trajectory file")
    parser.add_argument('-s', type=str, dest="tprfile", help="tpr file", default=None)
    parser.add_argument('-n', type=str, dest="ndx_file", help="index file")
    parser.add_argument('-pref', type=str, dest="prefix", help="common prefix to filename", default="")
    parser.add_argument('-i', type=str, dest="itp_files", help="itp file", nargs='*')
    parser.add_argument('-dists', default=None, const=".", nargs="?",
                        dest="distribution_data",
                        help="Save text files with time series and distribution data for interactions. Optionally provide a path (default: current dir).")
    parser.add_argument('-plots', default=None, const=".", nargs="?",
                        dest="plots",
                        help="Plot the reference and fits of bonded interactions. Optionally provide a path (default: current dir).")
    parser.add_argument('-plot-data', default=False, action="store_true",
                        dest="plot_data", help="Save a pickle file containing the input data for the plots (implies -plots)")
    parser.add_argument('-constraints', dest='constraint_convert', default=10000, type=int,
                        help="Force constant above which to convert bonds to constraints")
    parser.add_argument('-max-angle-fc', dest='max_angle_fc', default=600, type=float,
                        help="Maximum force constant (kJ/mol/rad^2) for angles; larger fitted values are capped. "
                             "For quartic (type 6) angles this is the curvature at the stiffest minimum, capped "
                             "by scaling all coefficients. Fitted values above 250 (or above the cap, if lower) "
                             "raise a warning")
    parser.add_argument('-angle-quartic', dest='angle_quartic', choices=['auto', 'never'], default='auto',
                        help="'auto' writes an angle as quartic (type 6) when that fits its distribution clearly "
                             "better than a harmonic potential, e.g. for bimodal angles; angles in a dihedral stay "
                             "type 10. 'never' writes only type 1/10")
    parser.add_argument('-temperature', dest='temperature', type=float, default=310,
                        help='Temperature to use in Boltzmann inversion')
    parser.add_argument('-precision', dest='precision', default=3, type=int,
                        help='Precision of variables written to itp')
    parser.add_argument('-max-dihedral', dest='max_dihedral', type=int, default=10,
                        help='Maximum multiplicity of dihedral to try stacking during dihedral fitting')
    parser.add_argument('-force-proper', default=False, action="store_true",
                        dest="multi_dihedral", help="Force the dihedral fitter to use stacked proper dihedrals and ignore fit statistics. See docs.")
    parser.add_argument('-dihedral-scaling', dest='dihedral_scaling', type=int, default=1e3,
                        help='Scale factor for strength of proper dihedral terms from fit to potential')
    parser.add_argument('-interactions', dest="int_mode", choices=["guess", "comments", "all"],
                        default="comments",
                        help="Interactions (angles and dihedrals) to fit. Will use only commented interactions in itp by default, or all interactions if 'all' is specified. Will guess interactions from the bonds if 'guess' is specified.")
    parser.add_argument('-dist-matrix', default=False, action="store_true",
                        dest="dist_matrix", help="Save text files with time series and distribution data for all pairwise bead distances")
    parser.add_argument('-lincs', default=False, action="store_true",
                        dest="estimate_lincs", help="Estimate the LINCS order required for solving the constraints in the molecule(s)")

    args = parser.parse_args()
    # saving the plot data implies making the plots (in the current dir by default)
    if args.plots is None and args.plot_data:
        args.plots = "."

    # load trajectory
    if args.tprfile:
        u = load_in_memory(args.tprfile, args.trajfile)
    else:
        u = load_in_memory(args.trajfile)

    # if itp file is provided use it
    if args.itp_files:
        ff = vermouth.forcefield.ForceField("dummy")
        for file_handle in args.itp_files:
            with open(file_handle) as _file:
                lines = _file.readlines()
            read_itp(lines, ff)

        fitter = InteractionFitter(constraint_converter=args.constraint_convert,
                                   max_dihedrals=args.max_dihedral,
                                   temperature=args.temperature,
                                   precision=args.precision,
                                   dihedral_scaling=args.dihedral_scaling,
                                   max_angle_fc=args.max_angle_fc,
                                   force_proper_dihedrals=args.multi_dihedral,
                                   angle_quartic=args.angle_quartic)
        
        interaction_mapper = ITPInteractionMapper(u, ff.blocks.values(), ff.blocks.keys())
        # loop over molecules
        for molname, block in ff.blocks.items():
            # check for virtualsites
            vs_constructors = virtualsite_atoms(block)
            # calculate distributions for interaction
            if args.int_mode == 'guess':
                guess_interactions(block)
            interaction_groups, initial_parameters, block_indices = interaction_mapper.get_interactions_group(molname, args.int_mode)

            fitter.dihedrals = interaction_groups # save dihedrals in fitter to later check if angles are part of dihedrals

            if not interaction_groups:
                print(f"WARNING: No interactions found in block {molname}. None will be fitted for this molecule.")
                if args.int_mode == 'comments':
                    print("\t Add them by commenting relevant lines in the itp file, use -interactions all, or -interactions guess.")
                elif args.int_mode == 'all':
                    print("\t Add them to the itp file, or use interactions guess.")
                else:
                    print("\t Check the formatting of the itp file.")
                continue
            for inter_name in RECOGNISED_INTERACTIONS:
                for (group_name, pair_idxs), (parameter_type) in zip(interaction_groups[inter_name].items(), initial_parameters[inter_name].values()):


                    distr, inter_type = interaction_distribution(u, inter_name, pair_idxs, group_name,
                                                     args.prefix, args.distribution_data,
                                                     parameter_type)


                    # fit the interactions
                    fitter.fit_interaction(distr, block_indices[inter_name][group_name], group_name, inter_type,
                                           vs_constructors)

                    if 'virtual' in inter_name:
                        mass_redistribution(block, pair_idxs)

            # assign each interaction type directly into the block.
            # Need to do this way to ensure, e.g. bonds/constraints are written properly
            interaction_finalising(block, fitter.interactions_dict)

            # make plots if we want to
            if args.plots:
                make_distribution_plot(fitter.plot_parameters,
                                       args.plot_data, name =f'{args.plots}/fitted_interactions')

            # write out the itp
            itp_writer(molname,
                       ff.blocks[molname],
                       command_used=' '.join(sys.argv),
                       )
        if args.dist_matrix:
            inter_type = 'distances'
            total = sum(
                len(interaction_mapper.get_pairwise_interaction(molname)[inter_type])
                for molname in ff.blocks
            )

            with tqdm(total=total, desc='Calculating pairwise distances') as pbar:
                for molname, block in ff.blocks.items():
                    interaction_groups = interaction_mapper.get_pairwise_interaction(molname)
                    for group_name, pair_idxs in interaction_groups[inter_type].items():
                        save = args.distribution_data if args.distribution_data else '.'
                        distr = interaction_distribution(
                            u, inter_type, pair_idxs, group_name, args.prefix, save=save
                        )
                        pbar.set_postfix_str(molname)
                        pbar.update(1)
    # write out using DeferredFileWriter to back up any existing files of the same names
    DeferredFileWriter().write()

    # constraint coupling analysis; purely diagnostic, so it runs after all
    # output is on disk and an error here cannot lose the fitted itps
    if args.itp_files:
        for molname, block in ff.blocks.items():
            report_constraint_coupling(u, block, args.estimate_lincs)

if __name__ == "__main__":
    main()
