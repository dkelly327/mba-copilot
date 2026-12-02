"""Tests for the starter questions drawn from the student's documents."""

from __future__ import annotations

import asyncio
import random
from types import SimpleNamespace
from typing import Any
from unittest import mock

from serverless.backend import index as backend


def _passage(doc: str, i: int, text: str | None = None) -> dict[str, Any]:
    return {"text": text if text is not None else f"{doc} passage {i}", "document_id": doc}


def test_sample_excerpts_spreads_across_documents():
    """One long document doesn't crowd out the others."""
    passages = [_passage("long", i) for i in range(20)] + [_passage("a", 0), _passage("b", 0)]
    picked = backend.sample_excerpts(passages, count=3, rng=random.Random(1))
    assert {p["document_id"] for p in picked} == {"long", "a", "b"}


def test_sample_excerpts_skips_empty_text_and_caps_the_count():
    """Blank passages are skipped, and it never invents more than exist."""
    passages = [_passage("a", 0, text="  "), _passage("a", 1), _passage("b", 0)]
    picked = backend.sample_excerpts(passages, count=5)
    assert len(picked) == 2
    assert all(p["text"].strip() for p in picked)


def test_parse_questions_reads_a_fenced_json_array():
    """Code fences, chatter, duplicates and non-strings are ignored."""
    raw = 'Here you go:\n```json\n["What is A?", "What is B?", "What is A?", 3]\n```'
    assert backend.parse_questions(raw, count=4) == ["What is A?", "What is B?"]


def test_parse_questions_caps_count_and_drops_overlong_ones():
    """At most `count` questions, none absurdly long."""
    raw = '["q1", "' + "x" * 500 + '", "q2", "q3", "q4", "q5"]'
    assert backend.parse_questions(raw, count=4) == ["q1", "q2", "q3", "q4"]


def test_parse_questions_gives_nothing_for_unreadable_replies():
    """A reply that is not a JSON list gives no questions (the app keeps its examples)."""
    assert backend.parse_questions("no list here", count=4) == []
    assert backend.parse_questions("[not json", count=4) == []


def _run_suggest(request: Any, matches: list[Any], reply: str) -> tuple[Any, Any, Any]:
    index = mock.MagicMock()
    index.query.return_value = SimpleNamespace(matches=matches)
    client = mock.MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]
    )
    with (
        mock.patch.object(backend, "get_pinecone_index", return_value=index),
        mock.patch.object(backend, "get_openai", return_value=client),
    ):
        result = asyncio.run(backend.suggest(request))
    return result, index, client


def _match(doc: str, text: str) -> Any:
    return SimpleNamespace(metadata={"text": text, "filename": f"{doc}.pdf", "document_id": doc})


def test_suggest_limits_the_search_to_the_selected_documents():
    """Only the ticked documents are sampled, and their text reaches the model."""
    request = backend.SuggestRequest(document_ids=["d1"])
    result, index, client = _run_suggest(
        request, [_match("d1", "The J-curve has four phases.")], '["What are the J-curve phases?"]'
    )
    assert result == {"questions": ["What are the J-curve phases?"]}
    assert index.query.call_args.kwargs["filter"] == {"document_id": {"$in": ["d1"]}}
    sent = client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "J-curve has four phases" in sent and "[d1.pdf]" in sent


def test_suggest_with_nothing_selected_asks_no_one():
    """With every document unticked, neither Pinecone nor the model is called."""
    with mock.patch.object(backend, "get_pinecone_index") as index:
        result = asyncio.run(backend.suggest(backend.SuggestRequest(document_ids=[])))
    assert result == {"questions": []}
    index.assert_not_called()


def test_suggest_with_no_passages_skips_the_model():
    """No uploaded text means no model call."""
    result, _, client = _run_suggest(backend.SuggestRequest(), [], "[]")
    assert result == {"questions": []}
    client.chat.completions.create.assert_not_called()
