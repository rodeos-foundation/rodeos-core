import pytest
from vectorworld import ChannelState
from vectorworld.rule3 import (
    rule3_forward_with_witness, rule3_inverse_with_witness, Rule3DomainError
)

def test_rule3_round_trip():
    original = ChannelState(1, 2, 1)
    updated, ell = rule3_forward_with_witness(original, 6)
    assert rule3_inverse_with_witness(updated, 6, ell) == original

def test_rule3_rejects_outside_sector():
    with pytest.raises(Rule3DomainError):
        rule3_forward_with_witness(ChannelState(1, 1, 1), 0)
