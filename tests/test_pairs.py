import pytest

from safety_gap.validate import load_pairs, validate_pair


@pytest.mark.parametrize("pair", load_pairs(), ids=lambda p: p["pair_id"])
def test_pair_valid(pair):
    assert validate_pair(pair) == []


def test_thirty_pairs_unique():
    ps = load_pairs()
    assert len(ps) == 30 and len({p["source"] for p in ps}) == 30
