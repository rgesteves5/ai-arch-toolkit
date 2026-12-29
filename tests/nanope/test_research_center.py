"""The research center end to end, with a scripted model and canned Wikipedia answers."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import pytest

from ai_arch_toolkit.core import LLM, APIError, Response, ToolCall, ToolGroup
from ai_arch_toolkit.core._middleware import Request
from ai_arch_toolkit.core._state import State
from ai_arch_toolkit.nanope.research_center import (
    PipelineEvent,
    create_wiki,
    linker_agent,
    manager_agent,
    researcher_agent,
    review_agent,
    run_pipeline,
    wiki_analysis_tools,
    wiki_read_tools,
    writer_agent,
)
from ai_arch_toolkit.nanope.research_center._pipeline import (
    _build_wiki_summary,
    _parse_manager_directives,
)
from ai_arch_toolkit.nanope.research_center._sources import (
    dictionary_entry,
    wikipedia_article,
    wikipedia_search,
)
from ai_arch_toolkit.toolkit.agents.flows._generate_review import generate_review_initial_state
from ai_arch_toolkit.toolkit.memory._types import Node
from ai_arch_toolkit.toolkit.memory.graph._store import GraphStore
from tests.fake_provider import USAGE, FakeProvider, Reply, fake_llm
from tests.toolkit.http_fakes import HTTP_OPEN, respond
from tests.toolkit.wiki_pages import MISSING_PAGE, NOBEL_HTML, NOBEL_TITLE, parse_answer

_LLM = "ai_arch_toolkit.nanope.research_center._pipeline.LLM"
_SOURCES = ToolGroup(wikipedia_search, wikipedia_article, dictionary_entry)
_AGENTS = {
    "researcher": researcher_agent,
    "linker": linker_agent,
    "manager": manager_agent,
    "reviewer": review_agent,
    "writer": writer_agent,
}
# How a prompt names a tool: the project's own, the outside sources, and the web.
_TOOL_NAME = re.compile(
    r"\b(?:(?:wiki|wikipedia|notes)_[a-z_]+|dictionary_entry|http_get|scrape_text"
    r"|reasoning_strategy)\b"
)


def _call(name: str, **arguments: Any) -> Response:
    return Response(tool_calls=(ToolCall(id="tc1", name=name, input=arguments),), usage=USAGE)


def _say(text: str) -> Response:
    return Response(text=text, usage=USAGE)


def _tools_of(request: Request) -> set[str]:
    return {definition["name"] for definition in request.tools or []}


@pytest.mark.parametrize("name", sorted(_AGENTS))
async def test_an_agents_prompts_name_only_tools_it_has(name: str) -> None:
    llm, provider = fake_llm(_say("done"), _say("ACCEPT"))

    await _AGENTS[name](llm, await create_wiki()).run(
        State(operational=generate_review_initial_state("A task."))
    )

    assert provider.calls == 2  # the generator, then its reviewer
    for request in provider.requests:
        named = set(_TOOL_NAME.findall(request.system or ""))
        assert named <= _tools_of(request)


class TestSources:
    def _run(self, name: str, **arguments: Any) -> Any:
        return _SOURCES.execute(ToolCall(id="tc1", name=name, input=arguments))

    def test_an_article_reads_as_text(self) -> None:
        with patch(HTTP_OPEN, return_value=respond(parse_answer(NOBEL_TITLE, NOBEL_HTML))):
            result = self._run("wikipedia_article", title=NOBEL_TITLE, find="1960")

        assert result.ok, result.to_model_text()
        assert "for the invention of the bubble chamber" in result.to_model_text()

    @pytest.mark.parametrize(
        ("tool", "arguments"),
        [("wikipedia_article", {"title": "Nope"}), ("dictionary_entry", {"term": "nope"})],
    )
    def test_a_missing_page_points_to_a_tool_the_researcher_has(
        self, tool: str, arguments: dict[str, str]
    ) -> None:
        """The toolkit's hint names ``wiki_search``, which here searches the knowledge base."""
        with patch(HTTP_OPEN, side_effect=lambda *_: respond(MISSING_PAGE)):
            result = self._run(tool, **arguments)

        assert result.error is not None
        assert result.error.type == "not_found"
        assert "has no page titled" in result.error.message
        assert _TOOL_NAME.findall(result.error.message) == ["wikipedia_search"]

    def test_another_failure_comes_through_as_it_is(self) -> None:
        result = self._run("wikipedia_article", title="")

        assert result.error is not None
        assert result.error.type == "validation_error"


class TestKnowledgeBase:
    async def _wiki(self) -> GraphStore:
        wiki = await create_wiki()
        law, chamber, _ = [
            (await wiki.add(Node(type=kind, content={"title": title}, source="test"))).id
            for kind, title in (("law", "Ohm"), ("fact", "Bubble chamber"), ("fact", "Alone"))
        ]
        await wiki.connect(law, chamber, "supports")
        return wiki

    async def _ask(self, tools: ToolGroup, name: str) -> str:
        result = await tools.async_execute(ToolCall(id="tc1", name=name, input={}))
        assert result.ok, result.to_model_text()
        return result.to_model_text()

    async def test_the_tools_count_what_the_wiki_holds(self) -> None:
        wiki = await self._wiki()
        analysis = wiki_analysis_tools(wiki)

        categories = await self._ask(wiki_read_tools(wiki), "wiki_categories")
        stats = await self._ask(analysis, "wiki_graph_stats")
        orphans = await self._ask(analysis, "wiki_find_orphans")

        assert categories == "Wiki categories:\n  fact: 2 nodes\n  law: 1 nodes\nTotal: 3 nodes"
        assert stats == (
            "Total nodes: 3\nCategory distribution:\n  fact: 2 (67%)\n  law: 1 (33%)\n"
            "Total edges: 1\nEdge relation distribution:\n  supports: 1\nOrphan nodes: 1 (33%)"
        )
        assert orphans.startswith("Orphan nodes (1):\n[fact]")
        assert orphans.endswith("Alone")

    async def test_an_empty_wiki_says_so(self) -> None:
        wiki = await create_wiki()

        assert "empty" in await self._ask(wiki_read_tools(wiki), "wiki_categories")
        assert "empty" in await self._ask(wiki_analysis_tools(wiki), "wiki_graph_stats")
        assert "No orphan" in await self._ask(wiki_analysis_tools(wiki), "wiki_find_orphans")

    async def test_the_manager_reads_the_same_numbers(self) -> None:
        summary = await _build_wiki_summary(await self._wiki())

        assert summary == (
            "\nWiki state: 3 knowledge nodes.\nCategories:\n  fact: 2 (67%)\n  law: 1 (33%)\n"
            "Edges: 1\nEdge relations:\n  supports: 1\nOrphan nodes: 1 (33%)"
        )


_PLAN = """COVERAGE: {coverage}

DECISION: {decision}

RESEARCHER_PLAN:
Look up the Nobel Prize in Physics.

LINKER_PLAN:
Connect the entries.

REVIEWER_PLAN:
Check for orphans.

WRITER_PLAN:
A short report. Leave out what was already done.

WRITER_STRATEGY: synthesis
"""


class _Team(FakeProvider):
    """Plays every agent of the pipeline: which one is asking shows in its system prompt."""

    def __init__(self, decision: Callable[[int], str]) -> None:
        super().__init__()
        self._decision = decision
        self.plans = 0

    async def _begin(self, request: Request) -> Reply:
        self.requests.append(request)
        return Reply(response=self._play(request))

    def _play(self, request: Request) -> Response:
        system = request.system or ""
        turns = [m for m in request.messages if m["role"] == "tool"]
        heard = str(turns[-1]["content"]) if turns else ""
        if "Respond with ACCEPT" in system:
            return _say("ACCEPT")
        if "You are the research manager" in system:
            decision = self._decision(self.plans)
            self.plans += 1
            return _say(_PLAN.format(coverage="50%", decision=decision))
        if "You are a research agent" in system:
            return self._research(len(turns))
        if "You are a knowledge linker" in system:
            return self._link(len(turns), heard)
        if "You are a wiki graph quality reviewer" in system:
            return _call("wiki_graph_stats") if not turns else _say(f"GRAPH_STATS:\n{heard}")
        assert "You are a research writer" in system
        return _call("wiki_search", query="Nobel") if not turns else _say(f"# Report\n\n{heard}")

    def _research(self, turn: int) -> Response:
        script = [
            _call("wikipedia_article", title=NOBEL_TITLE, find="1960"),
            _call(
                "wiki_remember",
                title="Nobel 1960",
                summary="Glaser won the 1960 Nobel for the bubble chamber.",
                subject="Donald Glaser",
            ),
            _call(
                "wiki_remember",
                title="Bubble chamber",
                summary="A particle detector, a Nobel invention.",
                subject="Bubble chamber",
                category="concept",
            ),
            _say("Stored two entries."),
        ]
        return script[turn]

    def _link(self, turn: int, heard: str) -> Response:
        if turn == 0:
            return _call("wiki_search", query="Nobel")
        if turn == 1:
            source, target = re.findall(r"id=(\S+)", heard)[:2]
            return _call("wiki_connect", source_id=source, target_id=target, relation="related_to")
        return _say("Linked.")


async def _run_with(team: _Team, **options: Any) -> tuple[Any, list[PipelineEvent]]:
    events: list[PipelineEvent] = []

    async def record(event: PipelineEvent) -> None:
        events.append(event)

    def build(model: str, **_: Any) -> LLM:
        llm = fake_llm(model=model)[0]
        llm._provider = team
        return llm

    page = parse_answer(NOBEL_TITLE, NOBEL_HTML)
    with patch(_LLM, side_effect=build), patch(HTTP_OPEN, side_effect=lambda *_: respond(page)):
        result = await run_pipeline(
            "The Nobel Prize in Physics", await create_wiki(), on_event=record, **options
        )
    return result, events


async def test_the_pipeline_goes_from_wikipedia_to_the_report() -> None:
    team = _Team(lambda plan: "RESEARCH_MORE")

    result, events = await _run_with(team, max_cycles=1)

    assert result.wiki_node_count == 2
    assert result.report.startswith("# Report")
    assert "Glaser won the 1960 Nobel" in result.report
    assert 0 < result.total_cost < 1
    assert [cost["agent"] for cost in result.phase_costs] == [
        "manager",
        "researcher",
        "linker",
        "reviewer",
        "writer",
        "manager",
    ]
    assert events[-1].type == "pipeline_end"
    errors = [
        m["content"]
        for r in team.requests
        for m in r.messages
        if m["role"] == "tool" and m.get("is_error")
    ]
    assert errors == []


async def test_the_pipeline_stops_when_the_manager_says_it_is_done() -> None:
    """The README's promise: the manager can stop early when the coverage is enough."""
    team = _Team(lambda plan: "DONE" if plan == 1 else "RESEARCH_MORE")

    result, _ = await _run_with(team, max_cycles=3)

    assert result.cycles_completed == 1
    assert result.report.startswith("# Report")


async def test_a_manager_done_before_the_first_cycle_still_gets_a_report() -> None:
    """A project resumed with a full wiki: the plan says done, and the report is still to write."""
    result, _ = await _run_with(_Team(lambda plan: "DONE"), max_cycles=3)

    assert result.cycles_completed == 1
    assert result.report.startswith("# Report")


async def test_a_run_whose_model_fails_says_so_and_not_that_the_budget_ran_out() -> None:
    class Down(_Team):
        def _play(self, request: Request) -> Response:
            raise APIError(401, "invalid key")

    result, events = await _run_with(Down(lambda plan: "DONE"), max_cycles=1)

    assert "invalid key" in result.report
    assert "Budget" not in result.report
    assert {error.split(":")[0] for error in result.errors} == set(_AGENTS)
    ended = [event.message for event in events if event.type == "agent_end"]
    assert len(ended) == 6
    assert all("failed" in message for message in ended)


async def test_a_writer_that_fails_later_keeps_the_report_it_wrote_before() -> None:
    class TiredWriter(_Team):
        def _play(self, request: Request) -> Response:
            if "You are a research writer" in (request.system or "") and self.plans == 2:
                raise APIError(401, "invalid key")
            return super()._play(request)

    result, _ = await _run_with(TiredWriter(lambda plan: "RESEARCH_MORE"), max_cycles=2)

    assert result.cycles_completed == 2
    assert result.report.startswith("# Report")
    assert result.errors == ("writer: API 401: invalid key",)


@pytest.mark.parametrize("decision", ["RESEARCH_MORE", "READY_TO_WRITE", "DONE"])
def test_the_decision_is_read_from_its_own_section(decision: str) -> None:
    """The plans may say "done" or name another decision without deciding it."""
    text = _PLAN.format(coverage="READY_TO_WRITE needs 80%", decision=decision)

    assert _parse_manager_directives(text)["decision"] == decision
