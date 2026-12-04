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
    assert len(st.candidates()) == 12 and st.candidates().count(RewardSettings()) == 1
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
    rows = {(r["load_weight"], r["overflow_penalty"], r["bypass_gate"]): r for r in (st.row(groups, alone, s) for s in st.candidates())}
    current = rows[(0.3, 0.1, True)]  # x 0.3, y 0.6, z 0
    assert current["current"] and current["groups_not_constant"] == 1 and current["share_not_constant"] == 0.5
    assert current["groups_ranked_differently"] == 0 and current["attempts_with_another_reward"] == 0
    off = rows[(0.3, 0.1, False)]  # z rises from 0 to 0.7 and passes both others
    assert off["groups_ranked_differently"] == 1 and off["attempts_with_another_reward"] == 1
    no_penalty = rows[(0.3, 0.0, True)]  # y 0.7: still first, so the same ranking, but another reward
    assert no_penalty["groups_ranked_differently"] == 0 and no_penalty["attempts_with_another_reward"] == 1
    assert rows[(0.2, 0.1, True)]["attempts_with_another_reward"] == 2  # x 0.2, y 0.7
    facts = st.facts(groups, alone)
    assert facts == {"attempts": 6, "in_groups": 5, "alone": 1, "full_mode": 3, "full_mode_in_groups": 3,
                     "ended_by_context_overflow": 1, "caught_by_the_bypass_gate": 1}
    assert "| 0.3 / 0.7 (current) | 0.1 | on | 1 of 2 (50%) | 0 | 0 |" in st.table(list(rows.values()))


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
