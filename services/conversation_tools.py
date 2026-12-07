"""Three deterministic, read-only documentation tools over a conversation's saved sources."""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from typing import Literal, TypedDict

from services.conversation_sources import Citation, Snapshot, cited_source

STOP_WORDS = set(
    "a an and are as at be by can code do does for from how i in is it its me of on or our "
    "please repository show that the their them these this to what where which with you".split()
)
REFERENCE = re.compile(r"\b(it|its|that|those|them|previous|earlier|above|same)\b", re.I)
OVERVIEW = re.compile(r"\b(overview|summari[sz]e|document|documentation|modules|functions|files)\b", re.I)
SOURCE_REQUEST = re.compile(r"\b(sources?|references?|passages?|quotes?|citations?|evidence|lines?|excerpts?|definitions?)\b", re.I)
RETURN_REQUEST = re.compile(r"\b(returns?|output|result)\b", re.I)


class RankedChunks(TypedDict):
    tool: Literal["search_chunks"]
    chunk_ids: list[str]
    based_on_turn_id: str | None


class ReadPassages(TypedDict):
    tool: Literal["read_passages"]
    citations: list[Citation]


class Draft(TypedDict):
    text: str
    citations: list[Citation]
    based_on_turn_id: str | None


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold())) - STOP_WORDS


def search_chunks(snapshot: Snapshot, question: str, previous: dict | None) -> RankedChunks:
    if previous and SOURCE_REQUEST.search(question):
        # An unqualified “Sources?” follows the last answer. A named subject starts a new search.
        qualifiers = _terms(SOURCE_REQUEST.sub(" ", question))
        if REFERENCE.search(question) or qualifiers <= {"give", "list", "open", "provide", "your", "answer"}:
            return {"tool": "search_chunks", "based_on_turn_id": previous["turn_id"],
                    "chunk_ids": [c["chunk_id"] for c in previous["draft"]["citations"]]}
    query = _terms(question)
    passages = snapshot["passages"]
    indexed = {}
    frequency = Counter()
    for key, passage in passages.items():
        terms = _terms(passage["relpath"] + " " + passage["excerpt"])
        indexed[key] = terms
        frequency.update(terms)
    candidates = []
    for key, terms in indexed.items():
        shared = query & terms
        if shared:
            weight = sum(1 + math.log((len(passages) + 1) / (frequency[t] + 1)) for t in shared)
            candidates.append((-weight, key))
    hits = [key for _, key in sorted(candidates)[:3]]
    based_on = None
    if previous and REFERENCE.search(question):
        prior = [c["chunk_id"] for c in previous["draft"]["citations"]]
        if prior and RETURN_REQUEST.search(question):
            based_on = previous["turn_id"]
            hits = [key for key in prior if key in hits] or prior
    if not hits and OVERVIEW.search(question):
        hits = sorted(passages)[:3]
    return {"tool": "search_chunks", "chunk_ids": hits, "based_on_turn_id": based_on}


def read_passages(snapshot: Snapshot, search: RankedChunks) -> ReadPassages:
    return {"tool": "read_passages", "citations": [cited_source(snapshot, key)
                                                  for key in search["chunk_ids"]]}


def _describe(citation: Citation) -> str:
    """Summarize declarations and return expressions without executing source."""
    if citation["language"] == "python":
        try:
            module = ast.parse(citation["excerpt"])
        except (SyntaxError, ValueError, RecursionError):
            module = None
        if module is not None:
            statements = []
            for node in module.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    doc = ast.get_docstring(node)
                    sentence = f"`{node.name}`"
                    if doc:
                        sentence += " — " + doc.splitlines()[0][:220]
                    if node.body and isinstance(node.body[-1], ast.Return) and node.body[-1].value:
                        value = ast.get_source_segment(citation["excerpt"], node.body[-1].value)
                        if value:
                            sentence += f" Returns `{' '.join(value.split())[:220]}`."
                    statements.append(sentence)
                    if len(statements) == 3:
                        break
            if statements:
                return " ".join(statements)
    return "Source excerpt: " + citation["excerpt"].splitlines()[0][:220]


def assemble_draft(question: str, read: ReadPassages, previous_turn_id: str | None) -> Draft:
    citations = read["citations"]
    if previous_turn_id and SOURCE_REQUEST.search(question):
        if not citations:
            return {"text": "The previous answer had no supporting citations.", "citations": [],
                    "based_on_turn_id": previous_turn_id}
        paragraphs = [f"[{i}] The previous answer cites `{c['relpath']}`, {c.get('line_basis', 'source file')} lines "
                      f"{c['start_line']}–{c['end_line']}.\n\n```{c['language']}\n{c['excerpt']}\n```"
                      for i, c in enumerate(citations, 1)]
    else:
        paragraphs = [f"[{i}] {_describe(c)}" for i, c in enumerate(citations, 1)]
    text = "\n\n".join(paragraphs) or "I could not find supporting source code for this question."
    return {"text": text, "citations": citations, "based_on_turn_id": previous_turn_id}
