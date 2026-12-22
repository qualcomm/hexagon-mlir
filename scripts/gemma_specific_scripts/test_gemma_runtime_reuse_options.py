import argparse

import pytest

from gemma_options import GemmaOptions


@pytest.mark.parametrize(
    "schedule,budget",
    [
        ("legacy", 8388608),
        ("whole-a-single-strip", 8388608),
        ("whole-a-grouped-panels", 2097152),
    ],
)
def test_runtime_reuse_cli_options_reach_compiler_only(schedule, budget):
    parser = argparse.ArgumentParser()
    GemmaOptions.add_arguments(parser)
    argv = (
        []
        if schedule == "legacy"
        else [
            "--enable-hexkl",
            "--hexkl-runtime-reuse-schedule",
            schedule,
            "--hexkl-runtime-reuse-vtcm-budget-bytes",
            str(budget),
        ]
    )
    options = GemmaOptions.from_args(parser.parse_args(argv))

    assert options.compiler_options()["hexKLRuntimeReuseSchedule"] == schedule
    assert options.compiler_options()["hexKLRuntimeReuseVtcmBudgetBytes"] == budget
    assert (
        not {"hexKLRuntimeReuseSchedule", "hexKLRuntimeReuseVtcmBudgetBytes"}
        & options.runtime_options().keys()
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hexkl_runtime_reuse_vtcm_budget_bytes": 0},
        {"hexkl_runtime_reuse_vtcm_budget_bytes": 2**63},
        {"hexkl_runtime_reuse_schedule": "bad-schedule", "enable_hexkl": True},
        {"hexkl_runtime_reuse_schedule": "whole-a-single-strip"},
        {
            "hexkl_runtime_reuse_schedule": "whole-a-single-strip",
            "enable_hexkl": True,
            "hexkl_mode": "macro",
        },
    ],
)
def test_runtime_reuse_rejects_invalid_or_incompatible_options(kwargs):
    with pytest.raises(ValueError):
        GemmaOptions(**kwargs)


@pytest.mark.parametrize(
    "argv,expected",
    [
        ([], "legacy"),
        (["--enable-hexkl"], "whole-a-single-strip"),
        (["--enable-hexkl", "--hexkl-mode", "macro"], "legacy"),
        (["--enable-hexkl", "--hexkl-mode", "micro-daemon"], "legacy"),
        (["--enable-hexkl", "--hexkl-runtime-reuse-schedule", "legacy"], "legacy"),
    ],
)
def test_runtime_reuse_default_is_micro_only(argv, expected):
    parser = argparse.ArgumentParser()
    GemmaOptions.add_arguments(parser)
    options = GemmaOptions.from_args(parser.parse_args(argv))
    assert options.enable_hexkl == bool(argv)
    assert options.compiler_options()["hexKLRuntimeReuseSchedule"] == expected
