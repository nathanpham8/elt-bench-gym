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


# ---- cell-level partial credit (a second setting, off by default) ----

def cells(per_column: dict, rows=8, modes=None, matched=(), keys_match=True, rows_got=None):
    """A graded table of `rows` rows whose creditable columns matched `per_column[c]` cells each."""
    modes = modes or {}
    return {"status": "ok", "match": False, "rows_expected": rows, "rows_got": rows if rows_got is None else rows_got,
            "matched": list(matched), "creditable": len(per_column),
            "creditable_matched": len([c for c in per_column if c in matched]),
            "creditable_columns": list(per_column), "key_columns_match": keys_match,
            "columns": {c: {"cells_matched": n, "gold_mode_count": modes.get(c, 1)} for c, n in per_column.items()}}


def test_cell_credit_of_one_column():
    from elt_rlvr.reward import cell_credit
    # 8 rows, the most common expected value fills 2 of them: a constant guess gets 2/8
    assert cell_credit(8, 2, 8) == 1  # the column fully right
    assert cell_credit(7, 2, 8) == pytest.approx((7 / 8 - 2 / 8) / (1 - 2 / 8))  # one row wrong: 5/6
    assert cell_credit(2, 2, 8) == 0  # every cell the most common value: exactly what the guess earns
    assert cell_credit(0, 2, 8) == 0  # every cell wrong: below the guess, floored at 0
    assert cell_credit(1, 2, 8) == 0  # worse than the guess, floored at 0
    assert cell_credit(7, 1, 8) == pytest.approx(6 / 7)  # all expected values distinct
    # every expected cell the same value: the formula is 0/0, so the column rule applies (all or nothing)
    assert cell_credit(8, 8, 8) == 1 and cell_credit(7, 8, 8) == 0
    assert cell_credit(0, 0, 0) == 0  # an empty expected table


def test_cell_credit_is_off_by_default_and_changes_only_partial_tables():
    on = RewardSettings(cell_credit=True)
    assert not RewardSettings().cell_credit
    one_row_wrong = cells({"a": 8, "b": 7, "c": 8}, modes={"b": 2}, matched=("k", "a", "c"))
    assert table_score(one_row_wrong) == pytest.approx(0.5 * 2 / 3)  # the column rule: b counts 0
    assert table_score(one_row_wrong, on) == pytest.approx(0.5 * (1 + 5 / 6 + 1) / 3)
    full = {**one_row_wrong, "match": True}
    assert table_score(full) == table_score(full, on) == 1  # a full match is 1 under both
    assert table_score(one_row_wrong, on) < 1  # a partial table always earns less than a full match


def test_cell_credit_needs_the_row_count_and_the_key_columns():
    on = RewardSettings(cell_credit=True)
    good = cells({"a": 7, "b": 7}, matched=("k",))
    assert table_score(good, on) == pytest.approx(0.5 * 6 / 7)
    assert table_score({**good, "rows_got": 9}, on) == 0  # wrong row count
    assert table_score({**good, "status": "quoted"}, on) == 0
    assert table_score(cells({}, matched=("k",)), on) == 0  # nothing creditable


def test_cell_credit_of_whole_tables():
    on = RewardSettings(cell_credit=True)
    all_mode = cells({"a": 3, "b": 1}, modes={"a": 3, "b": 1}, matched=("k",))  # each column filled with its mode
    assert table_score(all_mode, on) == 0
    all_wrong = cells({"a": 0, "b": 0}, modes={"a": 3}, matched=("k",))
    assert table_score(all_wrong, on) == 0
    none_counted = cells({"a": None}, matched=("k",))  # a column the attempt did not produce
    assert table_score(none_counted, on) == 0
    r = rep([cells({"a": 7, "b": 8}, matched=("k", "b")), t(match=True)])
    assert reward(r, on) == pytest.approx((0.5 * (6 / 7 + 1) / 2 + 1) / 2)


def test_wrong_key_columns_give_exactly_the_column_rule_score_under_the_cell_rule():
    """Case (a). The row count is right but a sort-key column is not: rows cannot be paired, so cells cannot be
    counted. The table then earns what the column rule gives it, not 0 and not a cell count."""
    on = RewardSettings(cell_credit=True)
    table = cells({"a": 8, "b": 7, "c": 3}, matched=("a",), keys_match=False)  # one of three creditable columns right
    assert table_score(table) == pytest.approx(0.5 * 1 / 3)
    assert table_score(table, on) == table_score(table)  # exactly the column rule
    assert table_score(table, on) != pytest.approx(0.5 * (1 + 6 / 7 + 2 / 7) / 3)  # not the cells of b and c
    nothing_right = cells({"a": 7, "b": 7}, matched=(), keys_match=False)
    assert table_score(nothing_right, on) == table_score(nothing_right) == 0
    for factor in (0.25, 0.75):  # at any partial factor
        s = RewardSettings(partial_factor=factor)
        assert table_score(table, RewardSettings(partial_factor=factor, cell_credit=True)) == table_score(table, s)
    r = rep([table, t(match=True)])
    assert reward(r, on) == reward(r) == pytest.approx((0.5 / 3 + 1) / 2)


def test_a_column_the_comparator_rejects_scores_zero_even_if_every_cell_is_counted_as_matching():
    """Case (b). Our cell count says all 8 cells of b match; the official comparator says b is not matched. The
    comparator decides: b earns 0 under the cell rule, and the disagreement is flagged."""
    from elt_rlvr.reward import cell_rule_disagreements
    on = RewardSettings(cell_credit=True)
    table = cells({"a": 8, "b": 8, "c": 7}, matched=("k", "a"))
    assert cell_rule_disagreements(table) == ["b"]
    assert table_score(table, on) == pytest.approx(0.5 * (1 + 0 + 6 / 7) / 3)  # a 1, b 0, c by its cells
    assert table_score(cells({"a": 8, "b": 8}, matched=("k", "a")), on) == pytest.approx(0.25)  # it was 0.5 before
    assert cell_rule_disagreements(cells({"a": 8, "b": 7}, matched=("k", "a"))) == []
    assert cell_rule_disagreements(cells({"a": 7}, matched=("k", "a"))) == []  # the other direction is not this case


def test_the_grader_flags_a_disagreement_in_the_report(monkeypatch):
    """The flag of case (b) comes from grading: the table lists the column, and the report's flags say so."""
    import pandas as pd

    from elt_rlvr import grader
    from elt_rlvr.reward import cell_rule_disagreements
    try:
        grader.official()
    except grader.GradingInvalid:
        pytest.skip("ELT-Bench clone not available")
    gold = pd.DataFrame({"k": ["1", "2", "3"], "v": ["a", "b", "c"]})
    got = pd.DataFrame({"k": ["1", "2", "3"], "v": ["a", "b", "x"]})
    assert "cell_count_disagrees" not in grader._compare(gold, got, ["k"], ["v"])
    monkeypatch.setattr(grader, "_cells_matched", lambda g, o: len(g))  # a cell count that wrongly says all match
    table = {"status": "ok", **grader._compare(gold, got, ["k"], ["v"])}
    assert table["cell_count_disagrees"] == ["v"] and table["matched"] == ["k"]
    assert cell_rule_disagreements(table) == ["v"]
    assert table_score(table, RewardSettings(cell_credit=True)) == 0 == table_score(table)


def test_every_report_saves_the_reward_under_both_rules(tmp_path):
    from elt_rlvr.episode import _save
    from elt_rlvr.reward import both_rules
    on = RewardSettings(cell_credit=True)
    partial = rep([cells({"a": 8, "b": 7}, matched=("k", "a")), t(match=True)])
    partial["tables"][1].update(creditable_columns=[], key_columns_match=True, matched=[], columns={})
    column, cell = (0.5 * 1 / 2 + 1) / 2, (0.5 * (1 + 6 / 7) / 2 + 1) / 2
    for settings, own in ((RewardSettings(), column), (on, cell)):  # whichever rule is on
        saved = _save(dict(partial), settings, None, None)
        assert saved["reward"] == pytest.approx(own) and saved["settings"]["cell_credit"] is settings.cell_credit
        assert saved["reward_by_rule"] == {"column_rule": pytest.approx(column), "cell_rule": pytest.approx(cell)}
    assert _save(rep([], status="invalid"), RewardSettings(), None, None)["reward_by_rule"] == {
        "column_rule": None, "cell_rule": None}
    old = rep([t(cm=5)])  # graded before the cell rule's names were saved: only the column rule can be given
    assert both_rules(old) == {"column_rule": pytest.approx(0.5 * 5 / 7), "cell_rule": None}
    gated_one = {**partial, "gated": True}
    assert both_rules(gated_one) == {"column_rule": 0.0, "cell_rule": 0.0}


def test_cell_credit_refuses_a_report_graded_before_it_existed():
    with pytest.raises(ValueError, match="creditable_columns"):
        table_score(t(cm=5), RewardSettings(cell_credit=True))
    assert table_score(t(cm=5)) == pytest.approx(0.5 * 5 / 7)  # the default rule still reads old reports
