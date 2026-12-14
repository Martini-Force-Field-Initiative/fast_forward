``ff_inter``
*************

Background
==========

To parameterise a molecule for the Martini force field, effective interactions between
beads need to be converted from the underlying mapped interactions between groups of atoms.
This can be achieved in fast forward using the ``ff_inter`` program, which takes a
mapped trajectory together with a topology file describing the system to calculate
the distributions of the interactions.

Options
=======

``ff_inter`` has the following options:

.. code-block:: none

  -f TRAJFILE           trajectory file (default: None)
  -s TPRFILE            tpr file (default: None)
  -n NDX_FILE           index file (default: None)
  -pref PREFIX          common prefix to filename (default: )
  -i [ITP_FILES ...]    itp file (default: None)
  -dists [DISTRIBUTION_DATA]
                        Save text files with time series and distribution data for interactions. Optionally provide a
                        path (default: current dir). (default: None)
  -plots [PLOTS]        Plot the reference and fits of bonded interactions. Optionally provide a path (default: current
                        dir). (default: None)
  -plot-data            Save a pickle file containing the input data for the plots (default: False)
  -constraints CONSTRAINT_CONVERT
                        Force constant above which to convert bonds to constraints (default: 10000)
  -max-angle-fc MAX_ANGLE_FC
                        Maximum force constant (kJ/mol/rad^2) for angles; larger fitted values are capped. For
                        quartic (type 6) angles this is the curvature at the stiffest minimum, capped by scaling all
                        coefficients. Fitted values above 250 (or above the cap, if lower) raise a warning
                        (default: 600)
  -angle-quartic {auto,never}
                        'auto' writes an angle as quartic (type 6) when that fits its distribution clearly better than
                        a harmonic potential, e.g. for bimodal angles; angles in a dihedral stay type 10. 'never'
                        writes only type 1/10
                        (default: auto)
  -temperature TEMPERATURE
                        Temperature to use in Boltzmann inversion (default: 310)
  -precision PRECISION  Precision of variables written to itp (default: 3)
  -max-dihedral MAX_DIHEDRAL
                        Maximum multiplicity of dihedral to try stacking during dihedral fitting (default: 10)
  -force-proper         Force the dihedral fitter to use stacked proper dihedrals and ignore fit statistics. See docs.
                        (default: False)
  -dihedral-scaling DIHEDRAL_SCALING
                        Scale factor for strength of proper dihedral terms from fit to potential (default: 1000.0)
  -interactions {guess,comments,all}
                        Interactions (angles and dihedrals) to fit. Will use only commented interactions in itp by default, or all interactions if 'all' is specified. Will guess interactions from the bonds if 'guess'
                        is specified. (default: comments)
  -dist-matrix          Save text files with time series and distribution data for all pairwise bead distances
                        (default: False)
  -lincs                Estimate the LINCS order required for solving the constraints in the molecule(s) (default:
                        False)

Example
=======

.. code-block::

    ff_inter -f mapped.xtc -s mapped.tpr -i molecule.itp -interactions comments -dists -dist-matrix -plots -lincs

In the above command, the ``ff_inter`` subprogram takes the mapped/pseudo-atomistic system described by ``mapped.tpr``
and ``mapped.xtc``, and interrogates the bonded interactions of the molecule described by ``molecule.itp``. On
completion, the subprogram will write out a new itp file (backing up the input one), with bonded parameters
derived from fittings to the interaction distributions in the input trajectory.

.. note::
    **What is an interaction and what do we mean by interrogating it?**

    Consider two coarse grained beads in the mapped trajectory that have a chemical bond between them in the
    coarse grained topology. A fundamental question for parameterising the molecule is `How far away are these
    two beads from each other, and so how long is the bond between them? How stiff should the resultant bond
    be?` One can extend this for further groups of three or four atoms with bonds between them, and ask the same
    question for angle and dihedral potentials in a coarse grained topology.

    By indicating that we want to investigate these interactions in the input topology file, we tell the ``ff_inter``
    subprogram to firstly generate time series data of these sets of beads, and then fit to time-averaged distributions,

By using the `comments` mode of the ``-interactions`` flag, only the interactions which have been specified by the
comments in the given itp file will be investigated and modified. More details and further options for this flag are
given below.

The ``-dists`` and ``-dist-matrix`` flags ensure that ``.dat`` files are written out for each interaction and
inter-bead distance in the molecule. These files are designed to be compatible later with the ``ff_assess`` subprogram.
Both the time series data file, and a time-averaged distribution of the data are written.
The time series file has one row per frame: the time (ns) in the first column, then one column per occurrence
of the interaction (e.g. per molecule). The distribution file has the bin centre and the probability density.
The bins of angles and dihedrals cover their full range (1° wide); those of bonds, constraints (0.01 Å) and
distances (0.05 Å) span the values of the trajectory, with an empty margin of three standard deviations for the
fitted bonds and constraints, and of one bin for distances.
``ff_assess`` compares a simulation with these distributions on their bins, extended where the simulation
goes beyond them.
The header line of each file gives the units: Å for distances, ° for angles and dihedrals.

The ``-plots`` flag generates a plot of the time-averaged interaction distributions, also showing how the subprogram has
fitted them. This may be useful for debugging poorly-fitted parameters during later optimisation.

Of these options, the trajectory, topology, and itp files are strictly necessary.
Other options are described below.

itp file format
===============

Denoting interactions
----------------------

Interactions can be computed from one or multiple itp files. The molecule name
is simply matched to those found in the tpr and trajectory file and then the
interactions are computed. Using the ``-interactions`` flag, users can specify which interactions to compute. 
By default or when using the ``-interactions comments`` flag, only interactions with a comment at the end of the line are computed.
This allows users to specify which interactions to compute and to group together repeated interactions by using the same comment.

For example, from the following entry the first two bonds are put in a group and computed together and
the last bond is skipped.

.. code-block:: none

    [ bonds ]
    1 2 1 2000 ; group1
    2 3 1 2000 ; group1
    4 5 1 1500 ; group2
    4 5 1 1000


With the ``-interactions all`` flag, all interactions in the input itp file are computed and modified in the output itp file,
regardless of whether they have comments or not. 
With the ``-interactions guess`` flag, interactions are guessed from the bonds in the input itp file. 
This may be useful for parameterising a single molecule with a minimal itp file describing only atoms and bonds, as described below.

Minimal itp files
-----------------

``ff_inter`` can generate all interactions implicitly from minimal itp files describing only
atoms and bonds, with the ``-interactions guess`` flag. This may be useful for parameterising a single molecule.
 In this case, the input itp file can look like:

.. code-block:: none

    [ moleculetype ]
    MOL     1

    [ atoms ]
    1 TYPE 1 RESNAME ATOMNAMEa 1
    2 TYPE 1 RESNAME ATOMNAMEb 2
    3 TYPE 1 RESNAME ATOMNAMEc 3
    4 TYPE 1 RESNAME ATOMNAMEd 4

    [ bonds ]
    1 2 1 0.1 10000 ; ATOMNAMEa_ATOMNAMEb
    2 3 1 0.1 10000 ; ATOMNAMEb_ATOMNAMEc
    2 4 1 0.1 10000 ; ATOMNAMEb_ATOMNAMEd
    3 4 1 0.1 10000 ; ATOMNAMEc_ATOMNAMEd

From a mapped trajectory for this molecule, ``ff_inter`` will write a new itp file for the
molecule containing fitted bonded parameters not only for bonds, but also for angles
and dihedrals that it automatically identifies resulting from the molecular graph.


File writing
------------

``ff_inter`` preserves existing itp files with identical names through safe file backups.

Distributions and plotting
===========================

Saving files
------------

``ff_inter`` computes time series and resulting distributions for input molecular topologies
for the interactions specified in itps. To save the text files, figures of fitted
distributions, and the data used for plotting, the ``-dists``, ``-dist-matrix``, ``-plots`` and ``-plot-data``
arguments can be used respectively. If the ``-prefix`` argument is given, it is used for
all file names in the output.

Two kinds of distribution files are written, designed in part for subsequent use with ``ff_assess``.


Plots
-----

.. image:: figs/fitted_interactions.png

The figure shown is an example of a distribution plot generated by ``ff_inter``. Each subplot
has a title corresponding to interaction type and the atoms involved. For each interaction
in the plot, the raw data (in blue) is plotted along with the fitted distribution (in red).



Plot data
----------

The plot data is saved as a pickle file. The pickle file contains a nested dictionary of
all the data required to generate the output plot, for users' own analysis and use.
The dictionary is structured to group individual interactions by their interaction type.
Each entry contains items to reproduce the plot, as well as basic fitting information. For
example, the angle entry shown below contains the arrays of the mapped distribution (``Angle``
and ``simulated_distribution``), as well as the fitted distribution determined by ``ff_inter``
(``fitted_distribution``). Finally it contains entries for the center and sigma
(``distribution_center`` and ``distribution_sigma``) of the fitted distribution used to
determine the parameters in the output itp file.

.. code-block:: none

    {
        "angles":{
            "ATOMNAMEa_ATOMNAMEb_ATOMNAMEc":
            {
                "Angle": [0.5, 1.5, 2.5, ... ],
                "distribution_center": 80.173,
                "distribution_sigma": 12.99018238723656,
                "fitted_distribution": [2.0831593372894023e-10, 3.330336459711729e-10, 5.292733885907642e-10, ... ],
                "simulated_distribution": [0.0, 0.0, 0.0, ...]
            },
            "ATOMNAMEb_ATOMNAMEc_ATOMNAMEd":
            {
                "Angle": [0.5, 1.5, 2.5, ... ],
                ...
            }
            ...
        }
        "bonds":{...}
        ...
    }



Quartic angles
==============

A single harmonic potential can't reproduce a bimodal or strongly skewed angle
distribution. For each angle, ``ff_inter`` therefore also fits the `quartic angle potential
<https://manual.gromacs.org/current/reference-manual/functions/bonded-interactions.html#quartic-angle-potential>`_
(GROMACS angle type 6):

.. math::

 V(\theta) = \sum_{n=0}^{4} C_n (\theta - \theta_0)^n

:math:`\theta_0` is written in degrees, and :math:`C_n` in kJ/mol/rad\ :sup:`n`. Because the harmonic
and quartic fits are made to the same data, their Akaike information criteria (AIC) can be
compared. The quartic potential is written only if its AIC is lower than that of the
harmonic fit by more than 30, so near-Gaussian angles stay harmonic. If too few bins are
sampled, or the quartic fit wins but is unusable (not converged, :math:`C_4 = 0`, or minimum
outside the sampled range), ``ff_inter`` prints a warning and keeps the harmonic fit.

``-max-angle-fc`` also applies to quartic angles. Their force constant is taken as the curvature
:math:`V''(\theta)` at the stiffest minimum, which is the :math:`k` of the harmonic potential that
matches it there. If it exceeds the cap, all coefficients are scaled down by the same factor.
This keeps the minima in place and lowers the barrier between them.

Angles that are part of a dihedral are always written as restricted bending (type 10),
because the quartic potential is finite at 180° and so can't keep the dihedral defined.
GROMACS computes type 6 angles on the CPU even with ``-bonded gpu``. Use
``-angle-quartic never`` to write only type 1/10 angles.


Dihedral fitting
================

One of the powerful features of ``ff_inter`` is the fitting of multiple functions to mapped
dihedral distributions. ``ff_inter`` will fit dihedrals of various multiplicities to fit
the underlying distributions to fit the form of `proper dihedral used by gromacs
<https://manual.gromacs.org/2024.4/reference-manual/functions/bonded-interactions.html#proper-dihedrals-periodic-type>`_.

``ff_inter`` will further try to discriminate between dihedrals of proper and improper types.
Based on fitting statistics, it will use either a series of increasing multiplicity
dihedrals or a gaussian function to fit the underlying data and determine the correct
output parameters for an itp file.

The ``-force-proper`` flag skips this proper/improper discrimination and always writes
stacked proper dihedrals, even for distributions that would otherwise be fitted as an
improper dihedral. The number of proper terms is still chosen from the fitting statistics,
up to ``-max-dihedral``. Note that a narrow, single-peaked distribution is reproduced only
approximately by a sum of cosines, which can introduce spurious side minima in the
resulting potential, so check the fits (e.g. with ``-plots``) when using this flag.

caveat emptor
-------------
While fitting multiple dihedrals may result in a faithful theoretical reproduction of
mapped dihedral distributions, it may not result in a production-stable molecule. The
``-max-dihedral`` and ``-dihedral-scaling`` arguments may be useful to optimise a
molecule topology for these purposes.

By default, ``ff_inter`` will attempt to fit up to 10 dihedrals of increasing multiplicities
in order to best match the underlying mapped dihedral distribution:

.. math::

 V_d(\phi_{ijkl}) = \sum_{n=1}^{\textit{max_dihedral} = 10} k_n(1+ cos(n\phi - \phi_{0,n}))

With the ``-max-dihedral`` argument, the maximum number of contributing functions can be limited
to a value as indicated in the sum. While the fitted distribution may not result in as
faithful a match, it may improve the stability of a molecule for simulation purposes.

The ``-dihedral-scaling`` argument may be similarly useful in preparing stable molecules. The
values of :math:`k_n` in the above description of the final function may be sufficiently
weak as to have little-to-no effect on the dihedral distribution during simulation. Therefore,
these factors are scaled by a fixed value when written to itp files. Nominally, this is 1000,
but this can be changed using the ``-dihedral-scaling`` argument.


Constraints
============

If the force constant of a bond is very high, it is usually better to convert it to
a `constraint <https://manual.gromacs.org/documentation/current/reference-manual/algorithms/constraint-algorithms.html>`_.
``ff_inter`` sets this value to be 10,000 kJ/mol/nm^2 by default, but this can be changed using
the ``-constraints`` argument.

Constraint coupling
-------------------

GROMACS solves constraints with `LINCS <https://manual.gromacs.org/documentation/current/reference-manual/algorithms/constraint-algorithms.html#lincs>`_,
which approximates the inverse of the constraint coupling matrix :math:`A` by a series expansion.
How quickly this series converges is set by the largest absolute eigenvalue :math:`\lambda_{max}` of :math:`A`.
Networks of coupled constraints, in particular fused triangles and rings, can lead to a large
:math:`\lambda_{max}` and inaccurate or unstable constraints (see Fabian *et al.*, *J. Chem. Theory Comput.* 2023,
`10.1021/acs.jctc.2c01032 <https://doi.org/10.1021/acs.jctc.2c01032>`_).

After all files have been written, ``ff_inter`` therefore analyses the constraints of every molecule.
Two constraints :math:`a{-}c` and :math:`c{-}b` that share an atom :math:`c` are coupled by

.. math::

 A_{ij} = -\frac{1}{m_c} S_i S_j \cos\theta_{acb}, \qquad S_i = \left(\frac{1}{m_a} + \frac{1}{m_c}\right)^{-1/2}

so only the masses and the angles :math:`\theta_{acb}` between coupled constraints are needed. The masses are
taken from the itp (falling back to the masses in the trajectory topology for atoms without a mass). The angles
are taken from the topology where possible, in this order:

1. **constraint triangle**: if :math:`a{-}b` is constrained as well, the angle follows exactly from the three
   constraint lengths;
2. **angle term**: the equilibrium angle :math:`\theta_0` of an angle :math:`a{-}c{-}b`;
3. **closing bond**: the equilibrium length of a bond :math:`a{-}b`, together with the two constraint lengths.

Angles that are not defined by the topology are averaged over all frames and all copies of the molecule in the
trajectory, taking periodic boundary conditions into account. If the molecule is not present in the trajectory,
such angles are assumed to be collinear (:math:`|\cos\theta| = 1`), which usually overestimates the coupling.
The report lists how many angles came from each source, and which ones were taken from the trajectory or assumed.

A report is always printed when :math:`\lambda_{max} \geq 0.8`. With the ``-lincs`` argument it is printed for
every molecule with constraints, together with an estimate of the required ``lincs-order``:

.. code-block:: text

    [ Constraint Coupling Report for GSH ]
    Largest eigenvalue: 0.48
    Estimated LINCS order: 6
    Angles between coupled constraints: 5 from angle term

The estimated order is the smallest order :math:`n` for which :math:`\lambda_{max}^n \leq 0.4^4`, i.e. that reaches
the accuracy of the GROMACS default (``lincs-order = 4``) for a typical eigenvalue of 0.4. This estimate is
conservative: GROMACS internally doubles the expansion order for constraints in coupled triangles, and
``lincs-iter`` corrects part of the remaining error, so the order needed in practice can be lower.

If :math:`\lambda_{max} \geq 1`, the LINCS expansion does not converge for any order and the constraints will not be
satisfied accurately. In this case a warning is printed and the bonded network should be changed, for example by
replacing some constraints with stiff bonds or by removing redundant constraints.

.. note::

   The analysis uses equilibrium values from the topology. For soft angle terms the actual angle, and with it the
   coupling, fluctuates during a simulation, as GROMACS recomputes :math:`A` at every step.

