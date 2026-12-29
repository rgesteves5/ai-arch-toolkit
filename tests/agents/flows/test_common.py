"""Tests for the helpers the flow factories share."""

from __future__ import annotations

import inspect

import pytest

from ai_arch_toolkit.core._content import cache, image
from ai_arch_toolkit.core._llm import LLM
from ai_arch_toolkit.toolkit.agents.flows._common import (
    RESERVED_LLM_KWARGS,
    parse_score,
    parse_steps,
    task_text,
)


def test_the_reserved_llm_kwargs_are_parameters_of_llm_complete() -> None:
    parameters = inspect.signature(LLM.complete).parameters

    assert set(RESERVED_LLM_KWARGS) == {"messages", "system", "tools"}
    assert set(RESERVED_LLM_KWARGS) <= set(parameters)


@pytest.mark.parametrize(
    ("reply", "score"),
    [
        ("0.7", 0.7),
        ("Score (0.0-1.0): 0.8", 0.8),
        ("Step 2 looks strong: 0.9", 0.9),
        ("Score: 1", 1.0),
        ("Score: .25", 0.25),
        ("The step is sound.", 0.5),  # no number: undecided
        ("8/10", 0.5),  # no number in [0, 1]: undecided
        ("Score: 0.7/1.0", 0.7),
        ("0.7 out of 1", 0.7),
        ("0.4 on a scale from 0 to 1", 0.4),
        ("0.4 (between 0.0 and 1.0)", 0.4),
        ("0.3 (1 = best)", 0.3),
        ("0.3 (0 is worst, 1 is best)", 0.3),
        ("1.0/1.0", 1.0),
        ("-0.5", 0.0),  # below the range: the lowest score
        ("between 0.4-0.6", 0.6),  # a hyphen between two numbers is not a sign
    ],
)
def test_a_score_is_the_last_number_in_range_of_the_reply(reply: str, score: float) -> None:
    assert parse_score(reply) == score


@pytest.mark.parametrize(
    "plan",
    [
        "1. look it up\n2. add it",
        "1) look it up\n2) add it",
        "**1.** look it up\n**2.** add it",
        "**1. look it up**\n**2. add it**",
        "Step 1: look it up\nStep 2: add it",
        "**Step 1:** look it up\n**Step 2:** add it",
        "### Step 1. look it up\n### Step 2. add it",
        "- 1. look it up\n- 2. add it",
        "  1. look it up\n  2. add it",
        "Here is the plan:\n1. look it up\n   1. a detail\n2. add it",
    ],
)
def test_a_numbered_list_is_read_in_the_shapes_models_write_it(plan: str) -> None:
    assert parse_steps(plan) == ["look it up", "add it"]


@pytest.mark.parametrize(
    ("text", "steps"),
    [
        ("Just look it up", ["Just look it up"]),
        ("- look it up\n- add it", ["- look it up\n- add it"]),
        ("In 2024. it rained", ["In 2024. it rained"]),
        ("1. **Look** it up", ["**Look** it up"]),
        (
            "### Step 1: Gather\n1. look\n2. add\n### Step 2: Write\n1. sum",
            ["look", "add", "sum"],
        ),
        ("1. look\n2. add\nTimeline:\n1) old\n2024: older", ["look", "add"]),
        ("1.\nlook it up\n2.\nadd it", ["look it up", "add it"]),
        ("Timeline:\n2024: old data", ["Timeline:\n2024: old data"]),
        ("  \n", []),
    ],
)
def test_a_text_with_no_numbered_list_is_one_step(text: str, steps: list[str]) -> None:
    assert parse_steps(text) == steps


def test_a_task_of_text_parts_is_their_text() -> None:
    assert task_text("why?") == "why?"
    assert task_text(["why", cache("these notes")]) == "why\nthese notes"


def test_a_task_with_an_image_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match=r"ImagePart.*react"):
        task_text(["what is this", image(b"\x89PNG\r\n\x1a\n")])
