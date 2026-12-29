"""Outside sources for the researcher: Wikipedia and Wiktionary, under names of their own.

The project's knowledge base is "the wiki", and its tools are ``wiki_search`` and ``wiki_read``: the
names the toolkit gives its Wikipedia tools. A ``ToolGroup`` holds one tool per name, and a model
that saw both could not tell them apart, so the toolkit's are wrapped here.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

from ai_arch_toolkit.core import Range, ToolFailure, ToolResult, tool
from ai_arch_toolkit.toolkit.tools import wiki_read, wiki_search, wiktionary_entry


@tool(capability="network")
def wikipedia_search(
    query: str,
    max_results: Annotated[int, Range(1, 50)] = 5,
    offset: Annotated[int, Range(0)] = 0,
) -> ToolResult:
    """Search English Wikipedia for articles.

    The query takes words, "an exact phrase", ``intitle:word``, or ``morelike:Title`` for the
    articles most like that one.

    Args:
        query: What to look for.
        max_results: How many articles to list.
        offset: How many results to skip; the footer gives the next offset.
    """
    return wiki_search(query, max_results=max_results, offset=offset)


@tool(capability="network")
def wikipedia_article(
    title: str,
    find: str = "",
    offset: Annotated[int, Range(0)] = 0,
) -> ToolResult:
    """Read an English Wikipedia article as text, or only the passages that mention a term.

    Args:
        title: The article's title, as ``wikipedia_search`` returns it.
        find: A term to look for: the answer is the passages around each match.
        offset: Where to start, in characters; the footer gives the next offset.
    """
    with _missing_page_hint("find the exact title with wikipedia_search"):
        return wiki_read(title, find=find, offset=offset)


@tool(capability="network")
def dictionary_entry(
    term: str,
    language: str = "English",
    offset: Annotated[int, Range(0)] = 0,
) -> ToolResult:
    """Read a term's dictionary entry, from the English Wiktionary: its senses by part of speech.

    Args:
        term: The word or phrase (case matters: "Polish" and "polish" are two entries).
        language: The language's English name, e.g. "French".
        offset: Where to start, in characters; the footer gives the next offset.
    """
    with _missing_page_hint("check the spelling, or look it up with wikipedia_search"):
        return wiktionary_entry(term, language, offset=offset)


@contextmanager
def _missing_page_hint(hint: str) -> Iterator[None]:
    """Give a missing page's failure a next step this agent has: the toolkit's names
    ``wiki_search``, which here searches the knowledge base."""
    try:
        yield
    except ToolFailure as failure:
        said, named, _ = failure.error.message.partition("; find the exact title with wiki_search")
        if not named:
            raise
        raise ToolFailure("not_found", f"{said}; {hint}") from failure
