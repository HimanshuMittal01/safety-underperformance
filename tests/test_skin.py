from safety_gap.skin import load_classeval


def test_load_classeval_has_candidates():
    d = load_classeval()
    assert "AccessGatewayFilter" in d and len(d) == 78
    assert {"skeleton", "test", "solution_code"} <= d["RegexUtils"].keys()
