import json

import pytest

from heretic.modifiers.raven_measurement import paired_kl


def test_paired_resume_and_census():
    ids = list("abcdefghi")
    controls = {k: dict.fromkeys(ids, v) for k, v in zip("abcd", range(4), strict=True)}
    calls = []
    saved = []

    def measure(k, i):
        calls.append((k, i))
        return ids.index(i) + (k == "a")

    def run(budget, refs, resume=None):
        return paired_kl(
            "run", ids, "ab", refs, budget, 888, measure, saved.append, resume
        )

    assert run(6, controls) == pytest.approx(1)
    first = calls.copy()
    assert len(first) == len(set(first)) == 12
    assert set(saved[0]["plan"]["controls"]) == {"c", "d"}
    for index in (4, 11):
        calls.clear()
        assert run(6, controls, json.loads(json.dumps(saved[index]))) == pytest.approx(
            1
        )
        assert calls == first[index + 1 :]
    with pytest.raises(ValueError, match="Changed"):
        run(7, controls, saved[0])
    for budget, refs in [(9, controls), (6, {"c": controls["c"]})]:
        calls.clear()
        assert run(budget, refs) == 1
        assert len(calls) == 18
