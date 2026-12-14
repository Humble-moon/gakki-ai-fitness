"""Behavior of the standalone defense demo, not fixtures for app tests."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_defense_demo.py"


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    cwd = tmp_path_factory.mktemp("not-repo")
    data_dir = cwd / "do-not-touch"
    caller_tmp = cwd / "caller-temp"
    caller_tmp.mkdir()
    initial_mtime = caller_tmp.stat().st_mtime_ns
    env = dict(os.environ, TMPDIR=str(caller_tmp), AUDIT_DB_PATH=str(data_dir / "audit.db"),
               HITL_DB_PATH=str(data_dir / "reviews.db"), COACH_REVIEW_MODE="manual",
               GRAPH_CHECKPOINT_BACKEND="postgres", PYTHON_DOTENV_DISABLED="0")
    result = subprocess.run([sys.executable, str(SCRIPT), "--json"],
                            cwd=cwd, env=env, capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stderr
    assert not data_dir.exists()
    assert caller_tmp.stat().st_mtime_ns == initial_mtime
    return json.loads(result.stdout)


def test_delivered_plan_traverses_the_real_graph(evidence):
    assert evidence["mode"] == "离线演示（替身模型）"
    plan = evidence["plan"]
    assert plan["status"] == "safe_delivered"
    assert plan["first_exercise"] == "上斜哑铃卧推"
    assert plan["retrieval_candidates"] > 0
    assert plan["safety_rounds"] >= 1


def test_saved_sets_are_read_back_before_rules_use_them(evidence):
    assert evidence["training"] == {"entries_saved": 1, "completed_sets": 1,
                                    "logged_reps": 8, "other_guest_log_count": 0}


def test_only_confirmed_adjustment_reaches_the_same_guests_next_plan(evidence):
    assert evidence["feedback"] == {
        "advice_source": "rule", "selected": "volume_cut", "persisted": True,
        "history_before_apply": True, "adjustment_before_apply": False,
        "next_planner_received_adjustment": True, "next_writer_received_adjustment": True,
        "other_guest_received_history": False, "other_guest_received_adjustment": False,
        "next_plan_reference": {"history_sessions": 1, "sets_delta": -1},
        "other_guest_reference_empty": True,
    }


def test_model_failure_is_not_an_emergency_or_delivered_plan(evidence):
    assert evidence["failure"] == {"terminal": "error", "code": "DEPENDENCY_UNAVAILABLE",
                                    "delivered": False, "retry_status": "safe_delivered"}


def test_client_disconnect_does_not_count_as_delivery_or_server_stop(evidence):
    assert evidence["cancel"] == {"client_disconnected_before_terminal": True,
                                   "terminal_observed": False,
                                   "server_stop_verified": False}


def test_emergency_skips_model_and_sends_no_training(evidence):
    assert evidence["emergency"] == {"status": "emergency_stopped", "plan_days": 0,
                                      "model_calls": 0, "stop_message_present": True}


def test_equipment_confirmation_changes_notice_not_the_delivery_contract(evidence):
    equipment = evidence["equipment"]
    assert "如果你家里没有" in equipment["unconfirmed_notice"]
    assert "你的器械清单里没有" in equipment["confirmed_notice"]
    assert equipment["confirmed_empty_status"] == "safe_delivered"
    assert equipment["confirmed_empty_equipment_notice"] is False


def test_repeat_in_new_process_does_not_inherit_a_previous_run(evidence, tmp_path):
    result = subprocess.run([sys.executable, str(SCRIPT), "--json"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == evidence
