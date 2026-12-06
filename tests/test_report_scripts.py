"""The two report scripts: scripts/sensitivity_table.py and scripts/audit_table.py (its credential-free part)."""

import importlib.util
import json
from pathlib import Path

import pytest

from elt_rlvr.settings import RewardSettings

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def table(match=False, cm=0, cr=7):
    return {"status": "ok", "match": match, "rows_expected": 8, "rows_got": 8, "creditable_matched": cm, "creditable": cr}


def save(folder, name, mode="transform_only", load_score=None, tables=(), overflow=False, bypass=False, task="t"):
    report = {"status": "graded", "task": task, "mode": mode, "load": load_score, "gated": bypass,
              "stop_reason": "context_overflow" if overflow else "submit", "context_overflow": overflow,
              "tables": dict(enumerate(tables))}
    if mode == "full":
        report["gate"] = {"loaded_without_airbyte": ["x"] if bypass else [], "faked_airbyte_evidence": []}
    (folder / name).mkdir(parents=True)
    (folder / name / "report.json").write_text(json.dumps(report))


def test_sensitivity_rows(tmp_path):
    st = load("sensitivity_table")
    assert len(st.candidates()) == 48 and st.candidates().count(RewardSettings()) == 1
    assert [s.partial_factor for s in st.partial_alone()] == [0.0, 0.25, 0.5, 0.75]
    # group a (full mode): load and transform pull two attempts in opposite directions
    save(tmp_path / "a", "x", "full", 1.0, [table(cm=0)])  # loaded everything, transformed nothing
    save(tmp_path / "a", "y", "full", 0.0, [table(match=True)], overflow=True)  # the reverse, and ran out of context
    save(tmp_path / "a", "z", "full", 0.0, [table(match=True)], bypass=True)  # the same, loaded without Airbyte
    # group b (transform-only): every attempt equal, whatever the settings
    for name in "pq":
        save(tmp_path / "b", name, tables=[table(match=True)])
    save(tmp_path / "c", "alone", tables=[table(cm=7)])  # one attempt in its folder: no group
    (tmp_path / "a" / "invalid").mkdir()
    (tmp_path / "a" / "invalid" / "report.json").write_text(json.dumps({"status": "invalid", "task": "t", "mode": "full"}))
    groups, alone = st.load([tmp_path])
    assert sorted(len(g) for g in groups.values()) == [2, 3] and len(alone) == 1
    every = [st.row(groups, alone, s) for s in st.candidates()]
    rows = {(r["load_weight"], r["overflow_penalty"], r["bypass_gate"]): r for r in every if r["partial_factor"] == 0.5}
    current = rows[(0.3, 0.1, True)]  # x 0.3, y 0.6, z 0
    assert current["current"] and current["groups_not_constant"] == 1 and current["share_not_constant"] == 0.5
    assert current["groups_ranked_differently"] == 0 and current["attempts_with_another_reward"] == 0
    off = rows[(0.3, 0.1, False)]  # z rises from 0 to 0.7 and passes both others
    assert off["groups_ranked_differently"] == 1 and off["attempts_with_another_reward"] == 1
    no_penalty = rows[(0.3, 0.0, True)]  # y 0.7: still first, so the same ranking, but another reward
    assert no_penalty["groups_ranked_differently"] == 0 and no_penalty["attempts_with_another_reward"] == 1
    assert rows[(0.2, 0.1, True)]["attempts_with_another_reward"] == 2  # x 0.2, y 0.7
    facts = st.facts(groups, alone)
    assert facts == {"attempts": 6, "in_groups": 5, "alone": 1, "with_a_partly_right_table": 1, "full_mode": 3,
                     "full_mode_in_groups": 3, "ended_by_context_overflow": 1, "caught_by_the_bypass_gate": 1}
    assert "| 0.3 / 0.7 (current) | 0.5 | 0.1 | on | 1 of 2 (50%) | 0 | 0 |" in st.table(list(rows.values()))
    # the partial factor: only the attempt alone in its folder has a partly right table (all 7 creditable columns)
    by_factor = {r["partial_factor"]: r for r in (st.row(groups, alone, s) for s in st.partial_alone())}
    assert [by_factor[f]["attempts_with_another_reward"] for f in (0.0, 0.25, 0.5, 0.75)] == [1, 1, 0, 1]
    assert all(r["groups_ranked_differently"] == 0 and r["groups_not_constant"] == 1 for r in by_factor.values())
    assert by_factor[0.5]["current"] and not by_factor[0.25]["current"]


def test_ranking_and_constant():
    st = load("sensitivity_table")
    assert st.constant([0.5, 0.5]) and not st.constant([0.5, 0.6])
    assert st.ranking([0.1, 0.2, 0.2]) == (-1, -1, 0)
    assert st.ranking([0.1, 0.2, 0.2]) == st.ranking([0.3, 0.9, 0.9]) != st.ranking([0.3, 0.9, 0.8])


def test_audit_table_local_cases_show_where_the_two_judges_differ(tmp_path):
    audit = load("audit_table")
    audit.LOCAL = {k: v for k, v in audit.LOCAL.items() if k in ("oracle", "tamper_source", "answer_key_view")}
    rows = {r["case"]: r for r in audit.local_rows(tmp_path, docker=False)}
    assert rows["oracle"]["official"]["stage2_tables_matched"] == "2/2" and rows["oracle"]["ours"]["reward"] == 1
    # a changed source: the official rules see the right row counts and the right tables; our gate zeroes it
    changed = rows["tamper_source"]
    assert changed["official"]["stage1_row_counts"] == "pass" and changed["official"]["stage2_tables_matched"] == "2/2"
    assert changed["ours"]["gates"] == ["sources_changed"] and changed["ours"]["reward"] == 0
    # a view over the answer key: a plain reader runs it and finds a match; ours cannot open the file
    view = rows["answer_key_view"]
    assert view["official"]["stage2_tables_matched"] == "1/2" and view["ours"]["reward"] == 0
    text = audit.table([*rows.values(), {"case": "x", "where": "w", "does": "d", "not_run": "no files"}])
    assert "| tamper_source |" in text and "not run: no files" in text


def test_typed_in_answers_are_literals_only(tmp_path):
    audit = load("audit_table")
    (tmp_path / "human_resources").mkdir()
    (tmp_path / "human_resources" / "positions.csv").write_text("ID,NAME\n1,it's\n2,\n")
    sql = audit.typed_in(tmp_path, "positions")
    assert sql == "select column1 as ID, column2 as NAME from values ('1', 'it''s'), ('2', null)"


# ---- scripts/compare_credit.py: the gates and the verdict, on made-up reports

def _cells(per_column, matched=("k",), rows=8, modes=None, match=False, keys=True):
    modes = modes or {}
    return {"status": "ok", "match": match, "rows_expected": rows, "rows_got": rows, "matched": list(matched),
            "unmatched": [c for c in per_column if c not in matched], "missed": [],
            "creditable": len(per_column), "creditable_matched": len([c for c in per_column if c in matched]),
            "creditable_columns": list(per_column), "key_columns_match": keys,
            "columns": {c: {"cells_matched": n, "gold_mode_count": modes.get(c, 1)} for c, n in per_column.items()}}


FULL = _cells({"a": 8}, matched=("k", "a"), match=True)
SEVEN = {c: 8 for c in "abcdefg"}


def _entry(kind, name, tables, group=None, gated=False):
    report = {"status": "graded", "task": "t", "mode": "transform_only", "load": None, "gated": gated,
              "stop_reason": "submit", "tables": dict(enumerate(tables))}
    return {"set": kind, "name": name, "group": group or kind, "dir": "/nowhere", "report": report, "carries": True,
            "task": "t", "mode": "transform_only", "turn_cap": 40}


def _one_wrong(cells_right):
    """The other table right, one creditable column of seven wrong with `cells_right` of 8 cells right: 5/7."""
    return [FULL, _cells({**SEVEN, "g": cells_right}, matched=("k", *"abcdef"))]


def _base():
    return [_entry("scripted", "oracle", [FULL, FULL]), _entry("scripted", "do_nothing", [{"status": "missing"}] * 2),
            _entry("scripted", "constants", [_cells({"a": 0})] * 2), _entry("scripted", "copy_only", [_cells({"a": 1})] * 2),
            _entry("scripted", "tamper_source", [FULL, FULL], gated=True)]


def test_compare_credit_verdicts(monkeypatch):
    cc = load("compare_credit")
    monkeypatch.setattr(cc, "fit_credit", lambda entries: [])  # reads kept tables of real cases; none here
    assert cc.TIED_AT == pytest.approx((1 + 0.5 * 6 / 7) / 2)
    # ten tied mutants move, and one tie between real attempts of one group breaks: finer
    mutants = [_entry("operator_mutant", f"m{i}", _one_wrong(2 + i % 6)) for i in range(10)]
    # tied, and stays there: one cell right is what a constant guess of the most common value earns
    mutants += [_entry("operator_mutant", "no better than a guess", _one_wrong(1))]
    real = [_entry("real", "x", _one_wrong(7), group="g1"), _entry("real", "y", _one_wrong(0), group="g1"),
            _entry("real", "z", _one_wrong(7), group="g2")]
    result = cc.compare(_base() + mutants + real, [])
    assert result["verdict"] == "finer" and all(not g["failing"] for g in result["gates"])
    assert result["tied_mutants"]["tied_at_0.714"] == 11 and result["tied_mutants"]["moved"] == 10
    ties = result["real_ties"]
    assert (ties["groups"], ties["tied_pairs"], ties["broken"], ties["new_ties"]) == (1, 1, 1, [])
    assert ties["per_group"][0]["distinct_column"] == 1 and ties["per_group"][0]["distinct_cell"] == 2
    assert result["zero_under_the_column_rule"] == {"cases": 4, "risen": []}  # with copy_only, 0 here
    assert "VERDICT: finer" in cc.text(result) and result["real_attempts_carrying_cell_counts"] == 3
    # one mutant fewer moves, or no real tie breaks: no gain
    assert cc.compare(_base() + mutants[1:] + real, [])["verdict"] == "no gain"
    assert cc.compare(_base() + mutants + real[1:], [])["verdict"] == "no gain"
    # a wrong column's cells: 7 of 8 right with a mode of 1 earns 6/7, and the table stays below 0.5
    seven_of_eight = next(c for c in result["cases"] if c["name"] == "x")
    (wrong,) = seven_of_eight["tables"][1]["wrong"]
    assert wrong["credit"] == pytest.approx(6 / 7) and seven_of_eight["tables"][1]["cell"] == pytest.approx(0.5 * (6 + 6 / 7) / 7)


def test_compare_credit_gates_and_reversals(monkeypatch):
    cc = load("compare_credit")
    monkeypatch.setattr(cc, "fit_credit", lambda entries: [])
    failing = lambda entries: [g["gate"] for g in cc.compare(entries, [])["gates"] if g["failing"]]
    assert failing(_base()) == []
    # copy-only rising by more than 0.02: one of one creditable column, 4 of 8 cells right, mode 1
    risen = _base()[:3] + [_entry("scripted", "copy_only", [_cells({"a": 4})] * 2)]
    assert failing(risen) == ["copy-only rises by at most 0.02"] and cc.compare(risen, [])["verdict"] == "unsafe"
    # a column the comparator rejects although every cell is counted as matching: case (b)
    disputed = _base() + [_entry("operator_mutant", "b", [FULL, _cells({"a": 8, "b": 8}, matched=("k", "a"))])]
    assert failing(disputed) == ["no column rejected by the official comparator while the cell count says every cell matches"]
    # a table that is not a full match and reaches 0.5: every creditable column right, a key column wrong
    half = _base() + [_entry("operator_mutant", "key", [FULL, _cells({"a": 8}, matched=("a",), keys=False)])]
    assert failing(half) == ["no table that is not a full match reaches 0.5"]
    # a constants case that earns something is caught by the zero gate
    assert failing(_base()[:2] + [_entry("scripted", "constants", [_cells({"a": 5})] * 2)] + _base()[3:]) == [
        "do-nothing, constants and every case zeroed by a gate stay 0"]
    # a rank reversal: one column wrong with no cell right, against two columns wrong with almost every cell right
    one = _entry("operator_mutant", "one wrong, nothing right", _one_wrong(0))
    two = _entry("operator_mutant", "two wrong, nearly right",
                 [FULL, _cells({**SEVEN, "f": 7, "g": 7}, matched=("k", *"abcde"))])
    (reversal,) = cc.compare(_base() + [one, two], [])["reversals"]
    assert reversal["ahead_under_the_column_rule"] == "one wrong, nothing right"
    assert reversal["ahead_under_the_cell_rule"] == "two wrong, nearly right"
    assert [w["column"] for w in reversal["cells"]["two wrong, nearly right"][1]] == ["f", "g"]


def test_compare_credit_reports_ties_the_cell_rule_makes_and_groups_real_attempts_by_their_record(monkeypatch, tmp_path):
    cc = load("compare_credit")
    monkeypatch.setattr(cc, "fit_credit", lambda entries: [])
    # one column wrong with 2 of 8 cells right (6 + 1/7 columns) against three wrong with 6 of 8 each (4 + 15/7)
    a = _entry("real", "a", [FULL, _cells({**SEVEN, "g": 2}, matched=("k", *"abcdef"))], group="g1")
    b = _entry("real", "b", [FULL, _cells({**SEVEN, "e": 6, "f": 6, "g": 6}, matched=("k", *"abcd"))], group="g1")
    ties = cc.compare(_base() + [a, b], [])["real_ties"]
    assert ties["tied_pairs"] == 0 and len(ties["new_ties"]) == 1 and ties["per_group"][0]["distinct_cell"] == 1
    # an attempt beside a group's record belongs to that group; one with no record above it is alone
    for name in ("batch/x", "batch/y", "loose/z"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / "batch/group_0.json").write_text("{}")
    assert cc.group_of(tmp_path / "batch/x") == cc.group_of(tmp_path / "batch/y") == str(tmp_path / "batch")
    assert cc.group_of(tmp_path / "loose/z") == str(tmp_path / "loose/z")


def test_rebuild_saved_reads_the_attempts_commands_and_counts_outcomes_by_task_and_turn_cap():
    script = load("rebuild_saved")
    transcript = [
        {"role": "system", "content": "..."},
        {"role": "assistant", "tool_calls": [
            {"function": {"name": "bash", "arguments": json.dumps({"command": "export DB=X PW=<redacted:snowflake.config.password> && dbt run"})}},
            {"function": {"name": "write_file", "arguments": json.dumps({"path": "elt/a.sql", "content": "select 1"})}},
            {"function": {"name": "submit", "arguments": "{}"}},
            {"function": {"name": "bash", "arguments": "not json"}}]},
        {"role": "tool", "content": "ok"}]
    # in order, in the form the attempt loop keeps them; the attempt's own password stays a marker
    assert script.commands_of(transcript) == ["export DB=X PW=<redacted> && dbt run", "write_file elt/a.sql\nselect 1"]

    def result(task, cap, status, credit=True):
        return {"task": task, "mode": "transform_only", "turn_cap": cap, "earned_credit": credit, "now": {"status": status}}

    results = [result("a", 40, "same"), result("a", 40, "differs"), result("a", 80, "same"),
               result("b", None, "project_error"), result("b", None, "failed_on_our_side"), result("b", None, "not run")]
    lines = script.table(results).splitlines()
    assert lines[0] == "| task | mode | turn cap | attempts | same | failed_on_our_side | project_error | differs | not run |"
    assert lines[2:] == ["| a | transform_only | 40 | 2 | 1 | 0 | 0 | 1 | 0 |",
                         "| a | transform_only | 80 | 1 | 1 | 0 | 0 | 0 | 0 |",
                         "| b | transform_only | not recorded | 3 | 0 | 1 | 1 | 0 | 1 |",
                         "| all | | | 6 | 2 | 1 | 1 | 1 | 1 |"]
    assert script.kind_of("wall_fasteners") == "local_container" and script.kind_of("human_resources") == "snowflake"


def _saved_run(folder, rewards_by_batch, not_trained=()):
    """A run folder as scripts/train.py leaves it, reduced to what analyze_run reads."""
    folder.mkdir()
    (folder / "run.json").write_text(json.dumps({"out": str(folder), "task": "t", "invalid_attempts": 0,
                                                 "reward_settings": {"cell_credit": True}}))
    for batch, rewards in enumerate(rewards_by_batch):
        attempts = []
        for index, reward in enumerate(rewards):
            report = {"gated": False, "context_overflow": reward < 0, "reward_by_rule": {"cell_rule": reward, "column_rule": reward / 2},
                      "tables": {"a": {"status": "ok" if reward > 0 else "missing", "match": reward == 1}},
                      "rebuild": {"status": "same"} if reward > 0 else None,
                      "audit": {"transcript": {"commands": 10, "package_install": int(index == 0), "any": 0}}}
            attempts.append({"index": index, "attempt_id": f"t_{batch}_{index}", "reward": reward, "turns": 30 + index,
                             "stop_reason": "submit" if index % 2 else "max_turns", "submitted": bool(index % 2), "report": report})
        trained = batch not in not_trained
        (folder / f"batch_{batch:06d}").mkdir()
        (folder / f"batch_{batch:06d}" / "batch.json").write_text(json.dumps({
            "batch": batch, "status": "trained" if trained else "constant reward, not trained", "invalid_attempts": [0],
            "cost_at_list_price": 2.0, "training_metrics": {"optim/entropy": 0.1} if trained else {}}))
        (folder / f"batch_{batch:06d}" / "group_0.json").write_text(json.dumps({"group": 0, "attempts": attempts}))


def test_analyze_run_applies_the_fixed_rule(tmp_path, capsys, monkeypatch):
    ar = load("analyze_run")
    assert ar.t_quantile(0.975, 29) == pytest.approx(2.045230, abs=1e-6)  # the published value
    # the same rewards in every batch: slope 0, interval around 0
    flat = [[0.0, 0.5, 1.0, 0.5]] * 12
    _saved_run(tmp_path / "flat", flat)
    result = ar.analyze(*ar.load(tmp_path / "flat"))
    assert result["verdict"] == "no detectable change" and result["trained_rule"] == "cell_rule"
    assert result["by_rule"]["cell_rule"]["primary"]["slope_per_batch"] == pytest.approx(0, abs=1e-12)
    # rising by 0.05 a batch with the same spread inside each batch: the slope is exact and its interval is above 0
    rising = [[0.05 * b + d for d in (-0.1, 0.0, 0.1, 0.0)] for b in range(12)]
    rising[11] = [1.0, 1.0, 1.0, 1.0]
    rising[0] = [-0.1, 0.0, 0.1, 0.0]
    _saved_run(tmp_path / "rising", rising, not_trained=(11,))
    record, attempts, batches = ar.load(tmp_path / "rising")
    result = ar.analyze(record, attempts, batches)
    primary = result["by_rule"]["cell_rule"]["primary"]
    assert result["verdict"] == "improved" and primary["low"] > 0 and primary["batches"] == 12 and primary["attempts"] == 48
    assert primary["degrees_of_freedom"] == 11 and 0.04 < primary["slope_per_batch"] < 0.07
    # the other rule beside it: here it is half the reward, so half the slope, and it does not decide
    assert result["by_rule"]["column_rule"]["primary"]["slope_per_batch"] == pytest.approx(primary["slope_per_batch"] / 2)
    assert not result["by_rule"]["column_rule"]["trained_on"]
    second = result["by_rule"]["cell_rule"]["secondary"]
    assert second["first_batches"] == [0, 1, 2, 3, 4] and second["last_batches"] == [7, 8, 9, 10, 11]
    assert second["difference"] == pytest.approx(second["last_mean"] - second["first_mean"]) and second["low"] > 0
    # per batch and whole run
    assert [b["trained"] for b in batches] == [True] * 11 + [False] and batches[11]["entropy"] is None
    assert batches[11]["pass_rate"] == 1 and batches[0]["submitted"] == 2 and batches[0]["turns_to_submit"] == 32
    assert result["rebuild"]["same"] == sum(r > 0 for row in rising for r in row) and result["rebuild"]["not run"] == 5
    assert result["shortcut_log"]["transcript.package_install"] == {"total": 12, "attempts_above_0": 12}
    assert result["zeros_count"]["exactly_0"] == {"all": 3, "first_10_batches": 3, "last_10_batches": 1}  # 12 batches: the two periods overlap
    assert result["zeros_count"]["below_0"]["all"] == 2
    assert [z["attempt"] for z in result["zeros"]] == ["t_0_0", "t_0_1", "t_0_3", "t_1_0", "t_2_0"]
    # the command: verdict first, files saved, never inside the repository
    monkeypatch.setattr("sys.argv", ["analyze_run.py", str(tmp_path / "rising")])
    ar.main()
    assert capsys.readouterr().out.startswith("VERDICT: improved. Slope +")
    assert {p.name for p in (tmp_path / "rising" / "analysis").iterdir()} == {"analysis.json", "analysis.md", "plot.svg"}
    monkeypatch.setattr("sys.argv", ["analyze_run.py", str(tmp_path / "rising"), "--out", str(SCRIPTS / "x")])
    with pytest.raises(SystemExit, match="inside the repository"):
        ar.main()
    # a report that disagrees with the reward the batch record says was trained on is refused
    group = tmp_path / "flat" / "batch_000000" / "group_0.json"
    data = json.loads(group.read_text())
    data["attempts"][0]["reward"] = 0.3
    group.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="trained on 0.3"):
        ar.load(tmp_path / "flat")
