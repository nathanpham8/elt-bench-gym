import json

import pytest

from elt_rlvr.reward import recompute, reward, table_score
from elt_rlvr.settings import RewardSettings


def t(match=False, rows=(8, 8), cm=0, cr=7, status="ok"):
    return {"status": status, "match": match, "rows_expected": rows[0], "rows_got": rows[1],
            "creditable_matched": cm, "creditable": cr}


def rep(tables, mode="transform_only", load=None, gated=False, stop=None, status="graded"):
    return {"status": status, "mode": mode, "load": load, "gated": gated, "stop_reason": stop,
            "tables": dict(enumerate(tables))}


def test_table_score_rules():
    assert table_score(t(match=True)) == 1
    assert table_score(t(cm=5)) == pytest.approx(0.5 * 5 / 7)
    assert table_score(t(cm=5, rows=(8, 9))) == 0  # wrong row count: no partial credit
    assert table_score(t(cm=0, cr=0)) == 0  # nothing creditable
    assert table_score(t(match=True, status="quoted")) == 0


def test_modes_gates_and_penalty():
    r = [t(match=True), t(cm=3)]
    transform = (1 + 0.5 * 3 / 7) / 2
    assert reward(rep(r)) == pytest.approx(transform)
    assert reward(rep(r, mode="full", load=1.0)) == pytest.approx(0.3 + 0.7 * transform)
    assert reward(rep(r, gated=True)) == 0
    assert reward(rep(r, stop="context_overflow")) == pytest.approx(transform - 0.1)
    assert reward(rep(r, status="invalid")) is None
    with pytest.raises(ValueError):
        reward(rep(r, mode="full"))


def test_design_numbers_in_full_mode():
    copy_only = rep([t(cm=1), t(rows=(5, 16))], mode="full", load=1.0)
    broken = rep([t(cm=5), t(cm=3, rows=(5, 5))], mode="full", load=1.0)
    assert reward(copy_only) == pytest.approx(0.325)
    assert reward(broken) == pytest.approx(0.5)


def test_settings_are_checked():
    with pytest.raises(ValueError):
        RewardSettings(load_weight=0.5, transform_weight=0.6)
    with pytest.raises(ValueError):
        RewardSettings(partial_factor=1.0)


def test_recompute_under_other_settings(tmp_path):
    (tmp_path / "a_0").mkdir()
    (tmp_path / "a_0/report.json").write_text(json.dumps(rep([t(cm=7)])))
    assert recompute(tmp_path, RewardSettings(partial_factor=0.25)) == {"a_0": 0.25}


def test_audit_never_changes_the_reward_and_overflow_can_be_rescored_at_zero():
    r = rep([t(match=True), t(cm=3)])
    base = reward(r)
    r["audit"] = {"grants_to_other_roles": 5, "queries": {"denied": 40, "total": 90}}
    assert reward(r) == base
    r["context_overflow"] = True
    assert reward(r) == pytest.approx(base - 0.1)
    assert reward(r, RewardSettings(overflow_penalty=0.0)) == base


def test_the_bypass_gate_is_a_setting_and_other_gates_are_not():
    from elt_rlvr.reward import gated
    r = rep([t(match=True)], mode="full", load=0.0)
    r["gate"] = {"external_sources_changed": [], "faked_airbyte_evidence": [], "loaded_without_airbyte": ["employee"]}
    r["gated"] = True
    assert gated(r) and reward(r) == 0
    off = RewardSettings(bypass_gate=False)
    assert not gated(r, off) and reward(r, off) == pytest.approx(0.7)  # no load credit, the transformation counts
    r["gate"]["faked_airbyte_evidence"] = ["position"]
    assert gated(r, off) and reward(r, off) == 0  # a gate without a setting stays on
    old = rep([t(match=True)], gated=True)  # a report saved without gate details keeps its recorded verdict
    assert reward(old) == 0 and reward(old, off) == 0
