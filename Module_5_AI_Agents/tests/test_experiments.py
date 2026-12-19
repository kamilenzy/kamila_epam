"""Verify that experiment metrics use the intended controlled conditions."""

import pytest

from experiments.run_all import experiment_a, experiment_b, experiment_c, experiment_d, experiment_e, experiment_g


@pytest.mark.asyncio
async def test_paired_trials_use_confirmed_locations_and_real_task_results():
    rows = await experiment_a(1)
    assert {row["strategy"] for row in rows} == {"parallel", "sequential"}
    assert all(row["status"] == "success" and row["complete"] for row in rows)
    assert all(row["mock_or_live_mcp_tool_invocations"] == 2 for row in rows)


@pytest.mark.asyncio
async def test_cache_conditions_and_deduplication_measure_actual_outcomes():
    cache_rows = await experiment_b()
    assert [row["cache_events"][0]["status"] for row in cache_rows] == [
        "miss", "hit", "bypassed", "expired",
    ]
    assert [row["mock_or_live_mcp_tool_invocations"] for row in cache_rows] == [1, 0, 1, 1]
    deduplication = await experiment_e()
    assert [row["unseen_returned"] for row in deduplication] == [5, 1, 0]
    assert all(row["identifier_overlap"] == 0 for row in deduplication)


@pytest.mark.asyncio
async def test_memory_and_lifecycle_experiments_validate_their_own_checks():
    memory = await experiment_d()
    assert all(row["passed"] for row in memory)
    lifecycle = await experiment_g()
    for row in lifecycle:
        assert row["ordering_correct"] and row["stage_statuses_correct"] and row["one_turn_recorded"]
        assert row["outcome_correct"] and row["tool_trace_matches_mock_calls"]
        assert row["memory_updated_as_expected"]


def test_frozen_intent_dataset_contains_contextual_and_routing_labels():
    rows, scores = experiment_c()
    assert len(rows) >= 60
    assert {"weather", "news", "both"} <= {row["context"] for row in rows}
    assert all(row["expected_route"] in {"weather", "news", "both", "none"} for row in rows)
    assert scores["sample_count"] == len(rows)
