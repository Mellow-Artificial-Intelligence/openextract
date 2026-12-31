"""Copy-paste recipes. openextract will not grow a batch framework.

The library is one call: a schema, a model, and a source. Split long documents,
cap how many ``extract_async`` calls run at once, and decide what a failed item
should do in your own code. Copy what you need. Nothing in this file is part of
the installed package.

``split_pdf`` and ``extract_long_pdf`` are illustrative. They need the
third-party ``pypdf`` package, which openextract does not depend on. The text
helpers use only the standard library and openextract:

    uv run python examples/recipes.py
"""

import asyncio
import io
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from openextract import Model, extract_async

Source = str | bytes | Path


class Notes(BaseModel):
    """A small schema for the recipes. Replace it with your own model."""

    title: str | None = Field(default=None, description="Document title, if this chunk states one.")
    points: list[str] = Field(default_factory=list, description="Facts stated in this chunk.")


def split_text(text: str, size: int) -> list[str]:
    """Split ``text`` into chunks of at most ``size`` characters."""
    if size < 1:
        raise ValueError("size must be at least 1")
    if not text:
        return []
    return [text[index : index + size] for index in range(0, len(text), size)]


def split_pdf(path: Path, pages_per_chunk: int = 10) -> list[bytes]:
    """Illustrative PDF split. Not part of openextract.

    Requires the third-party ``pypdf`` package. openextract does not install it
    and will not grow a document splitter. Copy this function if you want the
    pattern, then pass each chunk's bytes to ``extract`` with
    ``media_type="application/pdf"``.
    """
    if pages_per_chunk < 1:
        raise ValueError("pages_per_chunk must be at least 1")
    try:
        from pypdf import PdfReader, PdfWriter
    except ImportError as exc:
        raise RuntimeError(
            "split_pdf is an illustrative recipe and needs pypdf, which openextract does "
            "not install. Install it with `pip install pypdf`, or split the file yourself "
            "and pass the chunk bytes to extract()."
        ) from exc

    reader = PdfReader(str(path))
    chunks: list[bytes] = []
    for start in range(0, len(reader.pages), pages_per_chunk):
        writer = PdfWriter()
        for page in reader.pages[start : start + pages_per_chunk]:
            writer.add_page(page)
        buffer = io.BytesIO()
        writer.write(buffer)
        chunks.append(buffer.getvalue())
    return chunks


async def extract_bounded[T: BaseModel](
    schema: type[T],
    model: str | Model,
    sources: Sequence[Source],
    *,
    limit: int = 4,
    instructions: str | None = None,
    media_type: str | None = None,
) -> list[T | BaseException]:
    """Run ``extract_async`` on each source, with at most ``limit`` calls in flight.

    The returned list matches ``sources``. A failure is the exception object, not
    a raised error, so one bad item does not cancel the others.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    semaphore = asyncio.Semaphore(limit)

    async def one(source: Source) -> T:
        async with semaphore:
            return await extract_async(
                schema,
                model,
                source,
                instructions=instructions,
                media_type=media_type,
            )

    return list(await asyncio.gather(*(one(source) for source in sources), return_exceptions=True))


def separate_failures[T](
    outcomes: Sequence[T | BaseException],
) -> tuple[list[T], list[tuple[int, BaseException]]]:
    """Split ``extract_bounded`` results into successes and ``(index, error)`` pairs."""
    extracted: list[T] = []
    failed: list[tuple[int, BaseException]] = []
    for index, outcome in enumerate(outcomes):
        if isinstance(outcome, BaseException):
            failed.append((index, outcome))
        else:
            extracted.append(outcome)
    return extracted, failed


def merge_notes(parts: Sequence[Notes]) -> Notes:
    """Keep the first non-empty title and concatenate points in chunk order.

    This is one way to merge. Choose the rule that fits your schema. Summing a
    total that every chunk repeats would double-count it.
    """
    title = next((part.title for part in parts if part.title), None)
    points = [point for part in parts for point in part.points]
    return Notes(title=title, points=points)


async def extract_long_text(
    text: str,
    model: str | Model,
    *,
    chunk_size: int,
    limit: int = 4,
) -> tuple[Notes, list[tuple[int, BaseException]]]:
    """Split text, extract with a concurrency cap, and merge the chunks that succeeded."""
    outcomes = await extract_bounded(Notes, model, split_text(text, chunk_size), limit=limit)
    extracted, failed = separate_failures(outcomes)
    return merge_notes(extracted), failed


async def extract_long_pdf(
    path: Path,
    model: str | Model,
    *,
    pages_per_chunk: int = 10,
    limit: int = 4,
) -> tuple[Notes, list[tuple[int, BaseException]]]:
    """Illustrative: split a PDF, extract each chunk, and merge successes.

    Requires ``pypdf``. Adapt ``Notes`` and ``merge_notes`` to your schema.
    Chunks that fail are returned beside the merge; they do not cancel the rest.
    """
    chunks = split_pdf(path, pages_per_chunk)
    outcomes = await extract_bounded(
        Notes,
        model,
        chunks,
        limit=limit,
        media_type="application/pdf",
    )
    extracted, failed = separate_failures(outcomes)
    return merge_notes(extracted), failed


def main() -> None:
    text = (Path(__file__).parent / "fixtures/invoice.txt").read_text(encoding="utf-8")
    notes, failed = asyncio.run(
        extract_long_text(text, "openai:gpt-6.1-sol", chunk_size=80, limit=2)
    )
    for index, exc in failed:
        print(f"chunk {index} failed: {exc}", file=sys.stderr)
    print(notes.title)
    for point in notes.points:
        print(point)


if __name__ == "__main__":
    main()
