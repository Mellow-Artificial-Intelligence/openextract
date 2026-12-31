"""The copy-paste recipes run offline. They are not a batch framework."""

import asyncio
import importlib.util
import sys
from pathlib import Path

import httpx
import pytest

from openextract import ExtractionError
from tests.helpers import configured, output

ROOT = Path(__file__).resolve().parents[1]


def _load_recipes():
    spec = importlib.util.spec_from_file_location(
        "openextract_recipes", ROOT / "examples/recipes.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


recipes = _load_recipes()
FIXTURE = (ROOT / "examples/fixtures/invoice.txt").read_text(encoding="utf-8")


def test_split_text_rejects_bad_sizes_and_keeps_every_character():
    with pytest.raises(ValueError, match="at least 1"):
        recipes.split_text("abc", 0)
    assert recipes.split_text("", 10) == []
    assert recipes.split_text("abcdef", 2) == ["ab", "cd", "ef"]
    assert recipes.split_text("abcdef", 4) == ["abcd", "ef"]
    assert recipes.split_text("abcdef", 10) == ["abcdef"]


def test_split_pdf_is_illustrative_and_needs_pypdf(tmp_path):
    path = tmp_path / "invoice.pdf"
    path.write_bytes(b"%PDF-1.4 illustrative")
    with pytest.raises(ValueError, match="at least 1"):
        recipes.split_pdf(path, 0)
    if importlib.util.find_spec("pypdf") is not None:
        pytest.skip("pypdf is installed; this recipe is illustrative")
    with pytest.raises(RuntimeError, match="pypdf") as error:
        recipes.split_pdf(path)
    assert "pip install pypdf" in str(error.value)
    with pytest.raises(RuntimeError, match="illustrative"):
        asyncio.run(recipes.extract_long_pdf(path, "openai:gpt-6.1-sol"))


def test_merge_notes_keeps_the_first_title_and_concatenates_points():
    notes = recipes.Notes
    assert recipes.merge_notes([]) == notes()
    merged = recipes.merge_notes(
        [
            notes(title=None, points=["a"]),
            notes(title="", points=["b"]),
            notes(title="Invoice", points=["c"]),
            notes(title="Other", points=[]),
        ]
    )
    assert merged == notes(title="Invoice", points=["a", "b", "c"])


def test_separate_failures_preserves_successes_and_indexes():
    notes = recipes.Notes(title="Invoice", points=["120.00"])
    boom = RuntimeError("nope")
    extracted, failed = recipes.separate_failures([notes, boom, notes])
    assert extracted == [notes, notes]
    assert failed == [(1, boom)]


async def test_extract_bounded_returns_per_item_failures_in_order(provider):
    def handle(request):
        if request.url.path == "/missing":
            return httpx.Response(404)
        return httpx.Response(200, json=output(value={"title": "Invoice", "points": ["120.00"]}))

    provider.reply(handle)
    outcomes = await recipes.extract_bounded(
        recipes.Notes,
        configured(),
        ["Local chunk", Path("/missing/chunk.pdf"), "https://example.com/missing"],
        limit=3,
    )
    extracted, failed = recipes.separate_failures(outcomes)
    assert extracted == [recipes.Notes(title="Invoice", points=["120.00"])]
    assert isinstance(failed[0][1], FileNotFoundError)
    assert isinstance(failed[1][1], ExtractionError)
    assert [index for index, _ in failed] == [1, 2]


async def test_extract_bounded_caps_concurrency(monkeypatch):
    active = 0
    peak = 0
    release = asyncio.Event()

    async def fake(schema, model, source, instructions=None, media_type=None):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        # Wait until a second call is inside the semaphore, then let both finish.
        if peak < 2:
            await release.wait()
        else:
            release.set()
        active -= 1
        return recipes.Notes(title="Chunk", points=[source])

    monkeypatch.setattr(recipes, "extract_async", fake)
    sources = [f"chunk-{index}" for index in range(6)]
    results = await recipes.extract_bounded(recipes.Notes, "openai:test", sources, limit=2)
    assert results == [recipes.Notes(title="Chunk", points=[source]) for source in sources]
    assert peak == 2
    with pytest.raises(ValueError, match="at least 1"):
        await recipes.extract_bounded(recipes.Notes, "openai:test", sources, limit=0)
    assert await recipes.extract_bounded(recipes.Notes, "openai:test", [], limit=2) == []


async def test_extract_long_text_merges_successful_chunks(provider):
    def handle(request):
        return httpx.Response(200, json=output(value={"title": "Invoice", "points": ["120.00"]}))

    provider.reply(handle)
    notes, failed = await recipes.extract_long_text(FIXTURE, configured(), chunk_size=80, limit=2)
    assert failed == []
    assert notes.title == "Invoice"
    assert notes.points == ["120.00"] * len(recipes.split_text(FIXTURE, 80))
    assert len(provider.requests) == len(notes.points) > 1


def test_recipe_script_prints_merged_notes(provider, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    provider.reply(
        lambda request: httpx.Response(
            200, json=output(value={"title": "Invoice", "points": ["120.00"]})
        )
    )
    monkeypatch.setattr(sys, "argv", ["recipes.py"])
    recipes.main()
    printed = capsys.readouterr().out
    assert printed.startswith("Invoice\n")
    assert printed.count("120.00") == len(recipes.split_text(FIXTURE, 80))
