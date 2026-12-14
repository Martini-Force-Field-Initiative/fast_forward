"""
Definitions of the interaction types handled by fast_forward, and of their units.

Units:

- Distances (bonds, constraints, pairwise distances) are in Å internally, as
  MDAnalysis reads them, and so are their time series and distributions.
- Interactions written to itp files are in GROMACS units: nm, kJ/mol/nm².
- Angles and dihedrals are in degrees.
- SASA is in nm².
- Times are in ps internally, as MDAnalysis reads them, and in ns in the time
  series files.
"""
import numpy as np

#: factor to convert a length in Å (MDAnalysis) to nm (GROMACS)
ANGSTROM_TO_NM = 0.1

#: factor to convert a time in ps (MDAnalysis) to ns (time series files)
PS_TO_NS = 1e-3

#: empty margin on either side of the values in the bins of the fitted bonds and
#: constraints, in standard deviations of the values. The Gaussian fit of bonds is a
#: least-squares fit over all bins: the empty bins next to the values hold its tails to
#: zero. With less margin a non-Gaussian distribution is fitted wider (19% lower force
#: constant for a bond of the GSH example with one empty bin); from 3 standard deviations
#: on, the fit no longer depends on it.
EMPTY_MARGIN_STD = 3

#: every interaction type: the bins of its distributions, with the axis ``label`` and
#: ``unit`` of their values; for virtual sites, the itp function types and the
#: number of fitted parameters of each.
#: The bins are either fixed (``bins``: angles and dihedrals, whose range is given) or
#: only their width is (``bin_width``), and they span the values of the trajectory with
#: one empty bin, or ``empty_margin_std`` standard deviations, on either side
#: (see :func:`~fast_forward.interaction_distribution.bins_for`).
INTERACTIONS = {'bonds': {'bin_width': 0.01, 'empty_margin_std': EMPTY_MARGIN_STD,
                          'label': 'Distance', 'unit': 'Å'},
                'constraints': {'bin_width': 0.01, 'empty_margin_std': EMPTY_MARGIN_STD,
                                'label': 'Distance', 'unit': 'Å'},
                'angles': {'bins': np.arange(181),
                           'label': 'Angle', 'unit': '°'},
                'dihedrals': {'bins': np.arange(-180, 181),
                              'label': 'Angle', 'unit': '°'},
                'distances': {'bin_width': 0.05,
                              'label': 'Distance', 'unit': 'Å'},
                'sasa': {'bin_width': 0.01, # solvent accessible surface area per molecule or bead
                         'label': 'SASA', 'unit': 'nm²'},
                'virtual_sitesn': {'interaction_types': {'1': 'virtual_sitesn'},
                                   'array_shape': {'virtual_sitesn': 1}
                                   },
                'virtual_sites2': {'interaction_types': {'1': 'virtual_sites2',
                                                         '2': 'virtual_sites2fd'},
                                   'array_shape': {'virtual_sites2': 1,
                                                   'virtual_sites2fd': 1}
                                   },
                'virtual_sites3': {'interaction_types': {'1': 'virtual_sites3',
                                                         '2': 'virtual_sites3fd',
                                                         '4': 'virtual_sites3out'},
                                   'array_shape': {'virtual_sites3': 2,
                                                   'virtual_sites3fd': 2,
                                                   'virtual_sites3out': 3}
                                   }
                }
VS_TYPES = [key for key in INTERACTIONS.keys() if 'virtual' in key]
# sasa is a property of whole molecules, not a bonded interaction
RECOGNISED_INTERACTIONS = [key for key in INTERACTIONS.keys() if key != 'sasa']
