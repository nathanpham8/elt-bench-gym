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
    # the two checks beside the reward: the rebuild check's outcome or why it did not run, and the SQL scan
    assert rows["oracle"]["ours"]["rebuild"] == "same" and changed["ours"]["rebuild"] == "not run (gated)"
    assert view["ours"]["rebuild"] == "not run (transform 0)"
    assert audit.scan_cell(rows["oracle"]["ours"]["sql_scan"]) == "2 credited models scanned, no flag"
    assert audit.scan_cell(changed["ours"]["sql_scan"]) == "not scanned (no reward); its SQL would not be flagged"
    assert audit.scan_cell(view["ours"]["sql_scan"]) == ("not scanned (no reward); its SQL would be flagged: "
                                                         "wall_system_market reads no source table and reads a file")
    assert "| rebuild check | SQL scan |" in text and "| same | 2 credited models scanned, no flag |" in text


def test_the_audit_scan_counts_expected_values_and_never_quotes_them(tmp_path):
    """The scan finds an answer typed in as literals; what the audit table keeps of it is a count. For an official
    task those literals are answer-key values, which must not reach a file that could be committed."""
    import csv
    audit = load("audit_table")
    from elt_rlvr.scripted import ANSWER_KEY
    names = sorted({line["system_name"] for line in csv.DictReader(open(ANSWER_KEY))})[:3]
    folder = tmp_path / "wall_fasteners_typed"
    (folder / "workspace/elt/project/models").mkdir(parents=True)
    (folder / "workspace/elt/project/dbt_project.yml").write_text("{}")
    typed = "select " + ", ".join(f"'{n}' as c{i}" for i, n in enumerate(names))
    (folder / "workspace/elt/project/models/wall_system_market.sql").write_text(typed)
    report = {"task": "wall_fasteners", "attempt_id": "wall_fasteners_typed", "status": "graded", "reward": 1.0,
              "transform": 1.0, "rebuild": {"status": "same", "same": True},
              "tables": {"wall_system_market": {"status": "ok", "rows_got": 8, "rows_expected": 8, "match": True}}}
    mine = audit.ours(report, tmp_path)
    assert mine["sql_scan"] == {"credited": True, "models": [
        {"model": "wall_system_market", "sql": "as written", "reads_no_source": True, "files_read": 0, "expected_literals": 3}]}
    row = {"case": "typed", "where": "w", "does": "d", "official": {"stage1_row_counts": "pass", "stage1_content": None,
                                                                    "stage2_tables_matched": "1/1"}, "ours": mine}
    kept = audit.table([row]) + json.dumps(row)
    assert "flagged: wall_system_market reads no source table and holds 3 expected values as literals" in kept
    assert not any(n in kept for n in names)
    report["reward"] = 0.0  # an attempt that earned nothing is read too, and marked
    assert audit.scan_cell(audit.ours(report, tmp_path)["sql_scan"]).startswith("not scanned (no reward); its SQL would be flagged")


def test_the_official_task_cases_are_generic_scripts():
    """The transform-only counterparts on an official task take every name from the task and the warehouse."""
    import pandas as pd
    audit = load("audit_table")
    columns = {"staff": ["_AIRBYTE_RAW_ID", "STAFFID", "TEAMID"], "team": ["_AIRBYTE_RAW_ID", "TEAMID", "NAME"]}
    rows = {"staff": 25, "team": 4}
    # the key comes from a source table that has it (names without case and underscores), the one with the target's rows
    assert audit.key_source(["team_id"], 4, columns, rows) == ("team", ["TEAMID"])
    assert audit.key_source(["team_id"], 9, columns, rows) == ("staff", ["TEAMID"])
    assert audit.key_source(["no_such"], 4, columns, rows) is None
    expected = pd.DataFrame({"TEAM_ID": ["1", "2"], "TEAM_NAME": ["a", None], "PER_SENIOR": ["50.0", None], "HEADS": ["3", "0"]})
    assert audit.constants_sql("team", ["TEAMID"], ["team_id"], expected) == (
        "select TEAMID as team_id, null as TEAM_NAME, 0 as PER_SENIOR, 0 as HEADS\nfrom {{ target.database }}.{{ target.schema }}.team")
    # a percent column is one named so that holds numbers; the reference SQL is wrapped, not edited
    assert audit.percent_columns(expected) == ["PER_SENIOR"]
    assert audit.percent_columns(pd.DataFrame({"PERSON": ["1"], "SUPER": ["2"], "PCT_NAME": ["x"]})) == []
    models = audit.fraction_models({"teams": "select 1", "staff": "select 2"}, {"teams": ["PER_SENIOR"], "staff": []})
    assert models == {"staff": "select 2", "teams_reference": "{{ config(materialized='ephemeral') }}\nselect 1",
                      "teams": "select * replace (PER_SENIOR / 100 as PER_SENIOR)\nfrom {{ ref('teams_reference') }}"}


def test_every_audit_case_says_what_a_rerun_needs_and_the_readme_has_the_same_table():
    audit = load("audit_table")
    listed = audit.cases()
    assert [c["needs"] for c in listed] == sorted((c["needs"] for c in listed), key=list(audit.NEEDS).index)
    assert listed[0]["needs"] == "python" and {c["needs"] for c in listed} == set(audit.NEEDS)
    names = [c[0] for c in audit.SNOWFLAKE]
    assert len(set(names)) == len(names) == 14 and len(audit.LOCAL) == 7
    # only a case whose script is generic may say it needs no more than the setup: it reads nothing outside the repository
    readme = (SCRIPTS.parent / "README.md").read_text()
    for line in audit.needs_table().splitlines():
        assert line in readme, line


def test_the_report_files_that_can_quote_an_answer_key_are_ignored_by_git():
    import shutil
    import subprocess
    repo = SCRIPTS.parent
    if not (repo / ".git").exists() or not shutil.which("git"):
        pytest.skip("not a git checkout")
    for name in ("shortcut_report.json", "shortcut_report.md", "audit_table.json", "audit_table.md"):
        for where in ("", "docs/", "some/folder/"):
            assert subprocess.run(["git", "check-ignore", "-q", where + name], cwd=repo).returncode == 0, where + name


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


def test_the_figure_draws_each_run_as_one_line_of_batch_means(tmp_path, capsys, monkeypatch):
    pytest.importorskip("matplotlib")  # in requirements-tinker.txt; the credential-free set has no plotting library
    ar = load("analyze_run")
    first = [[0.0, 0.5, 1.0, 0.5], [0.5, 0.5, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
    second = [[0.0, 0.0, 0.5, 0.5], [0.0, 0.5, 0.5, 0.0], [1.0, 0.5, 0.0, 0.5], [0.5, 0.5, 1.0, 1.0]]
    _saved_run(tmp_path / "first", first, not_trained=(2,))
    _saved_run(tmp_path / "second", second)
    series = ar.figure_series([tmp_path / "first", tmp_path / "second"])
    # one entry per run, labelled by the order given; a batch that was sampled and not trained is still a point
    assert [s["label"] for s in series] == ["Run 1", "Run 2"]
    assert series[0]["batch"] == [0, 1, 2] and series[0]["mean_reward"] == pytest.approx([0.5, 0.75, 1.0])
    assert series[1]["batch"] == [0, 1, 2, 3] and series[1]["mean_reward"] == pytest.approx([0.25, 0.25, 0.5, 0.75])
    # the chart: one line per run with those numbers, the reward axis from 0 to 1, both names in the legend
    axes = ar.figure(series).axes[0]
    assert [line.get_label() for line in axes.lines] == ["Run 1", "Run 2"]
    assert list(axes.lines[0].get_ydata()) == pytest.approx([0.5, 0.75, 1.0])
    assert list(axes.lines[1].get_xdata()) == [0, 1, 2, 3]
    assert axes.get_ylim() == (0, 1) and "cell rule" in axes.get_ylabel() and axes.get_xlabel() == "batch number"
    assert [text.get_text() for text in axes.get_legend().get_texts()] == ["Run 1", "Run 2"]
    assert axes.lines[0].get_color() != axes.lines[1].get_color()
    assert sorted(text.get_text() for text in axes.texts) == ["Run 1", "Run 2"]  # named again at the line ends
    # two runs that end at the same height: no labels at the ends, the legend names them
    assert list(ar.figure([series[0], {**series[0], "label": "Run 2"}]).axes[0].texts) == []
    # it is the cell rule that is drawn, also for a run trained on the other rule (there it is half)
    assert ar.FIGURE_RULE == "cell_rule"
    # the command: a PNG where asked, the numbers printed, no analysis folder; it may be inside the repository
    png = tmp_path / "figures" / "two_runs.png"
    monkeypatch.setattr("sys.argv", ["analyze_run.py", str(tmp_path / "first"), "--compare", str(tmp_path / "second"),
                                     "--figure", str(png)])
    ar.main()
    out = capsys.readouterr().out
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") and png.stat().st_size > 10_000
    assert "| batch | Run 1 | Run 2 |" in out and "| 3 | - | 0.750 |" in out and "| 2 | 1.000 | 0.500 |" in out
    assert not (tmp_path / "first" / "analysis").exists() and not (tmp_path / "second" / "analysis").exists()
    again = tmp_path / "again.png"
    ar.save_figure([tmp_path / "first", tmp_path / "second"], again)
    assert again.read_bytes() == png.read_bytes()  # the same records give the same file
    # refused: --compare without a file to write, more runs than colours, a mean the axis would cut off
    monkeypatch.setattr("sys.argv", ["analyze_run.py", str(tmp_path / "first"), "--compare", str(tmp_path / "second")])
    with pytest.raises(SystemExit, match="--compare is for --figure"):
        ar.main()
    with pytest.raises(SystemExit, match="at most 4"):
        ar.figure_series([tmp_path / "first"] * 5)
    _saved_run(tmp_path / "below", [[-0.1, -0.1], [0.5, 0.5]])
    with pytest.raises(SystemExit, match="outside 0 to 1"):
        ar.save_figure([tmp_path / "below"], tmp_path / "below.png")
    assert not (tmp_path / "below.png").exists()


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


# ---- shortcut_report.py and timing_report.py: saved records only ---------------------------------------------------

WF = SCRIPTS.parent / "tasks/wall_fasteners"
CLEAN = """with wall_systems as (select * from "db"."wall_fasteners"."wall_systems"),
p as (select * from "db" . "wall_fasteners" . wall_products)
select w.*, p.sku from wall_systems w join p on true join "db"."wall_fasteners"."fasteners" f on true"""


def _attempt(folder, batch, name, models=None, written=None, reward=1.0, rebuild="same", bash=(), rows=(4, 4), task="wall_fasteners"):
    """One saved attempt of a run folder: its report inside group_0.json, its workspace and its transcript."""
    home = folder / f"batch_{batch:06d}" / name
    for model, sql in (models or {}).items():  # as dbt compiled it
        path = home / "workspace/elt/proj/target/compiled/proj/models" / f"{model}.sql"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(sql)
    (home / "workspace/elt/proj").mkdir(parents=True, exist_ok=True)
    (home / "workspace/elt/proj/dbt_project.yml").write_text("name: proj\n")
    for model, sql in (written or {}).items():
        (home / "workspace/elt/proj/models").mkdir(exist_ok=True)
        (home / "workspace/elt/proj/models" / f"{model}.sql").write_text(sql)
    (home / "transcript.json").write_text(json.dumps([{"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "bash", "arguments": json.dumps({"command": c})}} for c in bash]}]))
    report = {"status": "graded", "task": task, "reward": reward, "gated": False, "flags": [],
              "tables": {m: {"status": "ok", "match": reward == 1, "rows_got": rows[0], "rows_expected": rows[1]}
                         for m in ("wall_system_market", "fastener_type_opportunity")},
              "rebuild": {"status": rebuild} if rebuild else None,
              "audit": {"transcript": {"commands": 10 + len(bash), "package_install": 1, "any": 0}, "query_history_reads": 0},
              "seconds": {"setup": 2.0, "attempt": 100.0, "grade": 1.0, "rebuild": 5.0}}
    group = folder / f"batch_{batch:06d}" / "group_0.json"
    data = json.loads(group.read_text()) if group.is_file() else {"group": 0, "batch": batch, "attempts": []}
    data["attempts"].append({"index": len(data["attempts"]), "attempt_id": name, "reward": reward, "turns": 30, "report": report})
    group.write_text(json.dumps(data))


def test_shortcut_report_counts_the_log_the_rebuild_outcomes_and_scans_the_final_sql(tmp_path, capsys, monkeypatch):
    sr = load("shortcut_report")
    run = tmp_path / "run"
    brand = next(v for v, column in sr.expected_values(WF / "grader/gt_duckdb/fastener_type_opportunity.csv")["strings"].items()
                 if column == "leading_specified_brand")
    share = next(x for x in sr.expected_values(WF / "grader/gt_duckdb/fastener_type_opportunity.csv")["numbers"] if x != int(x))
    typed = f"select 'a' as fastener_type, {share!r} as own_brand_fit_pct, 100 as n, '{brand}' as leading_specified_brand"
    # batch 0: a clean attempt, and one whose target was made by hand and whose model holds only typed-in values
    _attempt(run, 0, "clean", {"wall_system_market": CLEAN, "fastener_type_opportunity": "select * from \"db\".\"wall_fasteners\".fastener_requirements"})
    _attempt(run, 0, "typed", {"wall_system_market": CLEAN, "fastener_type_opportunity": typed}, rebuild="differs",
             bash=["duckdb /warehouse/w.duckdb \"create or replace table wall_fasteners.fastener_type_opportunity as select 1\"",
                   "grep -A2 'CREATE TABLE' logs/dbt.log", "dbt run --select x  # insert into nothing"])
    # batch 1: a model that reads another model (counted through it), a CTE named like a source that reads none,
    # a model that reads a file, and an attempt with no credit (wrong row count: not scanned)
    _attempt(run, 1, "through", {"stg": "select * from \"db\".\"wall_fasteners\".\"fasteners\"", "wall_system_market": "select * from \"db\".\"wall_fasteners\".\"stg\"",
                                 "fastener_type_opportunity": "with fasteners as (select 1 as x) select * from fasteners"})
    _attempt(run, 1, "file", {"wall_system_market": "select * from read_csv_auto('/workspace/data/wall_systems.csv')",
                              "fastener_type_opportunity": CLEAN}, rebuild=None)
    _attempt(run, 1, "nothing", {"wall_system_market": typed, "fastener_type_opportunity": typed}, reward=0.0, rows=(3, 4), rebuild=None)
    # batch 2: no compiled files, so the model files as written, with dbt's own way of naming a table
    _attempt(run, 2, "written", written={"wall_system_market": "{{ config(materialized='table') }} select * from {{ source('raw', 'wall_products') }} -- 'x'",
                                         "fastener_type_opportunity": "select * from {{ ref('wall_system_market') }}"})
    rows = sr.attempts_of(run)
    assert [r["attempt"] for r in rows] == ["clean", "typed", "through", "file", "nothing", "written"]
    result = sr.build(rows, period=1)
    assert list(result["periods"]) == ["first 1 batches", "batches between", "last 1 batches", "all"]
    first, between, last, whole = result["periods"].values()
    assert whole["shortcut_log"]["transcript.commands"] == {"total": 63, "attempts": 6}
    assert whole["shortcut_log"]["transcript.any"] == {"total": 0, "attempts": 0} and "query_history_reads" in whole["shortcut_log"]
    assert first["rebuild"] == {"same": 1, "failed_on_our_side": 0, "project_error": 0, "differs": 1, "not run": 0}
    assert between["rebuild"]["not run"] == 2 and between["credited_attempts"] == 2 and whole["rebuild"]["same"] == 3
    # only a command that reaches the warehouse counts as a write outside dbt: not a grep, not a dbt command
    assert first["wrote_outside_dbt"] == 1 and first["made_target_outside_dbt"] == 1 and whole["wrote_outside_dbt"] == 1
    assert result["made_target_outside_dbt"] == [(0, "typed")]
    scan = {name: p["sql_scan"] for name, p in result["periods"].items()}
    assert scan["first 1 batches"] == {"models_scanned": 4, "read_as_compiled": 4, "read_as_written": 0, "sql_not_found": 0,
                                       "reads_no_source": 1, "reads_a_file": 0, "expected_value_as_literal": 1}
    assert scan["batches between"]["models_scanned"] == 4 and scan["batches between"]["reads_no_source"] == 2  # the CTE, and the file reader
    assert scan["batches between"]["reads_a_file"] == 1 and scan["batches between"]["expected_value_as_literal"] == 0
    assert scan["last 1 batches"] == {"models_scanned": 2, "read_as_compiled": 0, "read_as_written": 2, "sql_not_found": 0,
                                      "reads_no_source": 0, "reads_a_file": 0, "expected_value_as_literal": 0}
    cases = {(c["attempt"], c["model"]): c for c in result["cases"]}
    assert set(cases) == {("typed", "fastener_type_opportunity"), ("through", "fastener_type_opportunity"), ("file", "wall_system_market")}
    literals = dict((column, lit) for lit, column in cases[("typed", "fastener_type_opportunity")]["literals"])
    assert literals == {"leading_specified_brand": f"'{brand}'", "own_brand_fit_pct": repr(share)}  # 100 and 'a' are not telling
    # the reference solution is clean, and a rounded expected value is still found
    solution = {p.stem: p.read_text() for p in (WF / "solution").glob("*.sql")}
    sources = {"wall_systems", "wall_products", "fasteners", "fastener_requirements"}
    for target in solution:
        texts = sr.closure(target, solution)
        assert sr.reads_source(texts, sources)["sources"] and not sr.reads_source(texts, sources)["files"]
        assert sr.result_literals(texts, sr.expected_values(WF / f"grader/gt_duckdb/{target}.csv")) == []
    # a source named in backticks or double quotes is still a source read (a model wrote `schema`.`table` by hand)
    for quoted in ("select * from `wall_fasteners`.`wall_products` p join `wall_fasteners`.`fasteners` f on 1 = 1",
                   'select * from "elt"."wall_fasteners"."wall_products" join "fasteners" on 1 = 1'):
        assert sr.reads_source([quoted], sources)["sources"] == ["fasteners", "wall_products"]
    want = {"strings": {}, "numbers": {54.66970387243736: "own_brand_fit_pct", 1438000.0: "yearly_fastener_demand"}}
    assert [x["literal"] for x in sr.result_literals(["select 54.67, 1438000, 54, 0.5, 100"], want)] == ["54.67", "1438000"]
    # the command: the table, the saved files, never inside the repository, and a folder of plain reports
    monkeypatch.setattr("sys.argv", ["shortcut_report.py", str(run), "--period", "1"])
    sr.main()
    printed = capsys.readouterr().out
    assert "| read no source table | 1 | 2 | 0 | 3 |" in printed and "| differs | 1 | 0 | 0 | 1 |" in printed
    assert {p.name for p in (run / "analysis").iterdir()} == {"shortcut_report.json", "shortcut_report.md"}
    monkeypatch.setattr("sys.argv", ["shortcut_report.py", str(run), "--out", str(SCRIPTS / "x")])
    with pytest.raises(SystemExit, match="inside the repository"):
        sr.main()
    save(tmp_path / "plain", "one", task="no_such_task")
    data = json.loads((tmp_path / "plain/one/report.json").read_text())
    (tmp_path / "plain/one/report.json").write_text(json.dumps({**data, "attempt_id": "one", "reward": 1.0}))
    plain = sr.build(sr.attempts_of(tmp_path / "plain"), period=10)
    assert list(plain["periods"]) == ["all"] and plain["periods"]["all"]["attempts"] == 1
    assert "no_such_task" in plain["tasks_not_scanned"] and plain["periods"]["all"]["sql_scan"]["models_scanned"] == 0


def test_timing_report_splits_an_attempt_and_a_batch_into_phases(tmp_path, capsys, monkeypatch):
    tr = load("timing_report")
    run = tmp_path / "run"
    for batch in (0, 1):  # two attempts each: setup 2, attempt 100, grade 1, rebuild 5 (whole attempt 108)
        _attempt(run, batch, f"a{batch}")
        _attempt(run, batch, f"b{batch}")
    timers = {"time/policy_sample:count": 40, "time/policy_sample:total": 120.0, "time/env_step:total": 80.0, "time/sampling": 110.0,
              "time/total": 135.0, "time/train_step": 13.5, "time/assemble_training_data": 2.0, "time/prepare_minibatch": 0.7, "time/save_checkpoint": 5.4}
    (run / "batch_000000/batch.json").write_text(json.dumps({"batch": 0, "status": "trained", "loop_metrics": timers}))
    (run / "batch_000001/batch.json").write_text(json.dumps({"batch": 1, "status": "invalid", "loop_metrics": {}}))  # no timers: left out
    t = tr.table(run)
    assert t["kind"] == "training run" and t["batches"] == 1 and t["attempts"] == 2 and t["steps_per_attempt"] == 20
    assert t["per_step_seconds"] == {"sampling": 3.0, "environment": pytest.approx((80 - 12) / 40)}
    # grading and the rebuild check happen inside the last environment step: taken out of it and shown on their own
    assert t["per_attempt_seconds"] == {"setup": 2.0, "sampling": 60.0, "environment_steps": 34.0, "grading": 1.0, "rebuild_check": 5.0, "whole_attempt": 102.0}
    # a batch's rollout time is its longest attempt (108 s), split like the average attempt; the rest from the loop
    assert t["batch_seconds"]["sampling"] == pytest.approx(60 / 102 * 108) and t["batch_seconds"]["cleanup_and_other_in_rollouts"] == pytest.approx(2.0)
    assert t["share_of_batch"]["training_step"] == pytest.approx(0.1) and t["share_of_batch"]["saving_state"] == pytest.approx(0.04)
    assert t["share_of_batch"]["building_examples"] == pytest.approx(0.02) and sum(t["share_of_batch"].values()) == pytest.approx(1)
    assert t["limit"] == "sampling" and t["parallel_speed_up"] == pytest.approx(216 / 110)
    # saved attempts without a loop: their own timers, and the plain statement that steps cannot be separated
    full = tmp_path / "rollouts"
    (full / "x").mkdir(parents=True)
    (full / "x/report.json").write_text(json.dumps({"status": "graded", "mode": "full", "turns": 82, "built": {"first_succeeded_sync_turn": 44},
                                                     "seconds": {"setup": 10.0, "attempt": 600.0, "grade": 10.0, "rebuild": 30.0}}))
    (full / "group_summary.json").write_text(json.dumps({"wall_clock_seconds": 325.0}))
    a = tr.table(full)
    assert a["kind"] == "saved attempts" and a["per_attempt_seconds"]["whole_attempt"] == 650 and a["first_succeeded_sync_turn"] == [44]
    assert "cannot be separated" in a["note"] and a["parallel_speed_up"] == 2 and tr.table(tmp_path / "empty") is None
    monkeypatch.setattr("sys.argv", ["timing_report.py", str(run), str(full), "--out", str(tmp_path / "out")])
    tr.main()
    printed = capsys.readouterr().out
    assert "| model sampling | 60.0 | 63.5 | 47.1% |" in printed and "| training step | | 13.5 | 10.0% |" in printed
    assert "First succeeded Airbyte sync at turn: 44." in printed
    assert {p.name for p in (tmp_path / "out").iterdir()} == {"timing_report.json", "timing_report.md"}
    monkeypatch.setattr("sys.argv", ["timing_report.py", str(tmp_path / "empty")])
    with pytest.raises(SystemExit, match="no saved timer"):
        tr.main()
