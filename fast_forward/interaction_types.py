"""
Definitions of the interaction types handled by fast_forward, and of their units.

Units:

- Distances (bonds, constraints, pairwise distances) are in Å internally, as
  MDAnalysis reads them, and so are their time series and distributions.
- Interactions written to itp files are in GROMACS units: nm, kJ/mol/nm².
- Angles and dihedrals are in degrees.
- SASA is in nm².
"""
import numpy as np

#: factor to convert a length in Å (MDAnalysis) to nm (GROMACS)
ANGSTROM_TO_NM = 0.1

INTERACTIONS = {'bonds': {'bins': np.arange(0, 7, 0.01)
                          },
                'constraints': {'bins': np.arange(0, 7, 0.01)
                          },
                'angles': {'bins': np.arange(181)
                           },
                'dihedrals': {'bins': np.arange(-180, 181)
                              },
                'distances': {'bins': np.arange(0, 30, 0.05) # might need adjustment to allow for larger molecules
                              },
                'sasa': {'bins': np.arange(0, 100, 0.01) # nm^2, solvent accessible surface area per molecule
                         },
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
