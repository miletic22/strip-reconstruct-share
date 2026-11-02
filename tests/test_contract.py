from strip.contract import allows_flips


def test_flips_assumed_possible_when_the_manifest_does_not_say():
    assert allows_flips({"scenario": {}})
    assert allows_flips({})
    assert not allows_flips({"scenario": {"flips_possible": False}})
