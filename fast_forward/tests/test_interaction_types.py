import pytest
from fast_forward.interaction_types import INTERACTIONS, VS_TYPES
from fast_forward.interaction_plots import x_label


@pytest.mark.parametrize('inter_type', [key for key in INTERACTIONS if key not in VS_TYPES])
def test_every_distribution_type_has_a_label(inter_type):
    spec = INTERACTIONS[inter_type]
    assert x_label(inter_type) == f"{spec['label']} [{spec['unit']}]"


@pytest.mark.parametrize('inter_type, label', [('bonds', 'Distance [Å]'),
                                               ('constraints', 'Distance [Å]'),
                                               ('angles', 'Angle [°]'),
                                               ('dihedrals', 'Angle [°]'),
                                               ('distances', 'Distance [Å]'),
                                               ('sasa', 'SASA [nm²]')])
def test_x_label(inter_type, label):
    assert x_label(inter_type) == label


@pytest.mark.parametrize('inter_type', ['virtual_sites3', 'unknown'])
def test_x_label_without_unit(inter_type):
    assert x_label(inter_type) == ''
