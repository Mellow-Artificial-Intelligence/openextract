"""Sources: text, paths, URLs, and bytes become content with a detected media type."""

import asyncio
import mimetypes
import os
import threading
from pathlib import Path

import httpx
import pytest

from openextract import ExtractionError, _content, extract, extract_async
from tests.helpers import Invoice, configured, output

PDF_BYTES = b"%PDF-1.7 fake"
PDF_FILE = {
    "type": "input_file",
    "filename": "document.pdf",
    "file_data": "data:application/pdf;base64,JVBERi0xLjcgZmFrZQ==",
}


def ftyp(
    major: bytes, compatible: bytes = b"", *, size: int | None = None, extra: bytes = b""
) -> bytes:
    """A minimal ISO-BMFF file that starts with an ``ftyp`` box."""
    body = b"ftyp" + major + b"\x00\x00\x00\x00" + compatible
    declared = 4 + len(body) if size is None else size
    return declared.to_bytes(4, "big") + body + extra


def document(provider):
    """The source as the Responses API received it."""
    return provider.bodies[-1]["input"][0]["content"][-1]


@pytest.mark.parametrize(
    "source",
    [
        "Total due: 120.00",
        "Vendor: Café 東京\nTotal due: 120.00\n",
        "%PDF is literal text here",
        '{"total": 120.00}',
        "x" * 10000,
        "  Total due: 120.00  ",
    ],
    ids=["plain", "unicode", "signature", "json", "long", "padded"],
)
async def test_strings_are_text(run, provider, source):
    assert await run(Invoice, configured(), source) == Invoice(total=42)
    assert document(provider) == {"type": "input_text", "text": source}


def test_text_defaults_to_plain_text():
    assert _content.load("Total due: 120.00", None).media_type == "text/plain"


async def test_string_never_reads_a_matching_local_file(run, provider, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    Path("invoice.txt").write_text("Private local document", encoding="utf-8")
    await run(Invoice, configured(), "invoice.txt")
    assert document(provider) == {"type": "input_text", "text": "invoice.txt"}


async def test_path_is_read_and_typed_by_extension(run, provider, tmp_path):
    path = tmp_path / "invoice.pdf"
    path.write_bytes(PDF_BYTES)
    await run(Invoice, configured(), path)
    assert document(provider) == PDF_FILE


async def test_missing_path_raises_file_not_found(run):
    with pytest.raises(FileNotFoundError):
        await run(Invoice, configured(), Path("/missing/invoice.pdf"))


def test_3gp_files_are_typed_as_video(tmp_path):
    path = tmp_path / "clip.3gp"
    path.write_bytes(b"\x00\x00\x00\x18ftyp3gp4")
    assert _content.load(path, None).media_type == "video/3gpp"


async def test_async_directory_path_raises_is_a_directory(tmp_path):
    with pytest.raises(IsADirectoryError):
        await extract_async(Invoice, configured(), tmp_path)


async def test_async_unreadable_path_raises_permission_error(tmp_path):
    path = tmp_path / "invoice.pdf"
    path.write_bytes(PDF_BYTES)
    path.chmod(0)
    try:
        # Windows keeps owner-read after chmod(0), so the file stays readable.
        if os.access(path, os.R_OK):
            pytest.skip("chmod(0) does not deny reads on this platform")
        with pytest.raises(PermissionError):
            await extract_async(Invoice, configured(), path)
        with pytest.raises(PermissionError):
            extract(Invoice, configured(), path)
    finally:
        path.chmod(0o644)


def _block_path_reads(monkeypatch):
    """Hold ``Path.read_bytes`` until the test releases it. Returns the two events."""
    entered = threading.Event()
    release = threading.Event()
    original = Path.read_bytes

    def blocked(self):
        entered.set()
        if not release.wait(2):
            raise TimeoutError("timed out waiting to finish the local file read")
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", blocked)
    return entered, release


async def test_async_local_file_read_does_not_block_the_event_loop(provider, tmp_path, monkeypatch):
    path = tmp_path / "invoice.pdf"
    path.write_bytes(PDF_BYTES)
    entered, release = _block_path_reads(monkeypatch)

    extraction = asyncio.create_task(extract_async(Invoice, configured(), path))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        heartbeat = asyncio.Event()

        async def beat():
            heartbeat.set()

        await beat()
        assert heartbeat.is_set()
        assert not extraction.done()
        release.set()
        assert await extraction == Invoice(total=42)
        assert document(provider) == PDF_FILE
    finally:
        release.set()
        if not extraction.done():
            extraction.cancel()
            with pytest.raises(asyncio.CancelledError):
                await extraction


async def test_concurrent_async_local_file_reads_overlap(provider, tmp_path, monkeypatch):
    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"
    first.write_bytes(PDF_BYTES)
    second.write_bytes(PDF_BYTES)
    started = 0
    both_started = threading.Event()
    release = threading.Event()
    original = Path.read_bytes
    lock = threading.Lock()

    def blocked(self):
        nonlocal started
        with lock:
            started += 1
            if started == 2:
                both_started.set()
        if not release.wait(2):
            raise TimeoutError("timed out waiting to finish the local file read")
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", blocked)
    tasks = [
        asyncio.create_task(extract_async(Invoice, configured(), first)),
        asyncio.create_task(extract_async(Invoice, configured(), second)),
    ]
    try:
        assert await asyncio.to_thread(both_started.wait, 2)
        release.set()
        assert await asyncio.gather(*tasks) == [Invoice(total=42), Invoice(total=42)]
        assert len(provider.requests) == 2
    finally:
        release.set()
        for task in tasks:
            if not task.done():
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task


async def test_cancelling_extract_async_during_a_local_file_read(provider, tmp_path, monkeypatch):
    path = tmp_path / "invoice.pdf"
    path.write_bytes(PDF_BYTES)
    entered, release = _block_path_reads(monkeypatch)

    extraction = asyncio.create_task(extract_async(Invoice, configured(), path))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        extraction.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(extraction, 1)
        assert provider.requests == []
    finally:
        release.set()


def test_office_extensions_do_not_depend_on_the_system_media_type_table(monkeypatch, tmp_path):
    monkeypatch.setattr(mimetypes, "guess_type", lambda name: (None, None))
    for media_type, extension in _content.DOCUMENT_EXTENSIONS.items():
        path = tmp_path / f"File{extension.upper()}"
        path.write_bytes(b"PK\x03\x04\xff")
        assert _content.load(path, None).media_type == media_type


def test_webp_extension_does_not_depend_on_the_system_media_type_table(monkeypatch, tmp_path):
    monkeypatch.setattr(mimetypes, "guess_type", lambda name: (None, None))
    path = tmp_path / "pic.webp"
    path.write_bytes(b"xxxx")
    content = _content.load(path, None)
    assert content.media_type == "image/webp"
    assert content.is_image


async def test_bytes_are_typed_by_their_leading_bytes(run, provider):
    await run(Invoice, configured(), b"\x89PNG....")
    assert document(provider) == {
        "type": "input_image",
        "image_url": "data:image/png;base64,iVBORy4uLi4=",
    }


@pytest.mark.parametrize(
    "data,media_type",
    [
        (b"%PDF-1.4", "application/pdf"),
        (b"\xff\xd8\xff\xe0", "image/jpeg"),
        (b"GIF89a", "image/gif"),
        (b"ID3\x04", "audio/mpeg"),
        (b"fLaC", "audio/flac"),
        (b"OggS", "audio/ogg"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "image/webp"),
        (b"RIFF\x00\x00\x00\x00WAVEfmt ", "audio/wav"),
        (b"RIFF\x00\x00\x00\x00AVI LIST", None),
        (b"\x00\x00\x00\x18ftypmp42", "video/mp4"),
        (b"\x00\x00\x00\x08ftyp", "video/mp4"),
        (ftyp(b"mp42"), "video/mp4"),
        (ftyp(b"qt  "), "video/mp4"),
        (ftyp(b"isom", b"iso2mp41"), "video/mp4"),
        (ftyp(b"heic", b"mif1heic"), "image/heic"),
        (ftyp(b"heix"), "image/heic"),
        (ftyp(b"mif1", b"heicmiaf"), "image/heic"),
        (ftyp(b"mif1", b"miaf"), "image/heif"),
        (ftyp(b"msf1"), "image/heif"),
        (ftyp(b"avif", b"mif1miaf"), "image/avif"),
        (ftyp(b"avis"), "image/avif"),
        (ftyp(b"mif1", b"avifmiaf"), "image/avif"),
        (ftyp(b"M4A ", b"mp42isom"), "audio/mp4"),
        (ftyp(b"M4B "), "audio/mp4"),
        (ftyp(b"mp42", b"isomM4A "), "audio/mp4"),
        (ftyp(b"mp42", extra=b"heic"), "video/mp4"),
        (ftyp(b"mp42", size=0, compatible=b"M4A "), "audio/mp4"),
        (ftyp(b"heic", size=12), "image/heic"),
        (ftyp(b"mp42", compatible=b"iso"), "video/mp4"),
        (b"plain text, caf\xc3\xa9", "text/plain"),
        ("Café".encode("utf-16"), "text/plain"),
        (b"\x00\x00\xfe\xff\x00\x00\x00A", "text/plain"),
        (b"\x80\x81\x82\xff", None),
    ],
)
def test_sniffs_media_type(data, media_type):
    assert _content._sniff(data) == media_type


def test_uninferable_media_type_raises():
    with pytest.raises(ValueError, match="media_type"):
        extract(Invoice, configured(), b"\x80\x81\x82\xff")


@pytest.mark.parametrize(
    "data,media_type,empty",
    [
        (b"", "text/plain", True),
        (b"  \n\t", "text/plain", True),
        (b"\xc2\xa0", "text/plain", True),
        (b"Total due: 120.00", "text/plain", False),
        (b"{}", "application/json", False),
        (b"  \n", "application/json", True),
        (b"", "application/pdf", True),
        (b"  \n", "application/pdf", False),
        (b"%PDF-1.7 fake", "application/pdf", False),
        (b"", "image/png", True),
        (b"\x89PNG....", "image/png", False),
    ],
    ids=[
        "empty-text",
        "whitespace-text",
        "nbsp-text",
        "plain-text",
        "json",
        "whitespace-json",
        "empty-pdf",
        "whitespace-pdf",
        "pdf",
        "empty-image",
        "png",
    ],
)
def test_empty_content_depends_on_bytes_and_text_whitespace(data, media_type, empty):
    assert _content.Content(data, media_type).is_empty is empty


@pytest.mark.parametrize(
    "source,media_type",
    [
        ("", None),
        ("  \n\t", None),
        (b"", None),
        (b" \n", None),
        (b"", "application/pdf"),
        (b"", "image/png"),
    ],
    ids=[
        "empty-text",
        "whitespace-text",
        "empty-bytes",
        "whitespace-bytes",
        "empty-pdf",
        "empty-png",
    ],
)
async def test_empty_sources_are_rejected_before_a_model_request(run, provider, source, media_type):
    kwargs = {} if media_type is None else {"media_type": media_type}
    with pytest.raises(ValueError, match="The source is empty") as error:
        await run(Invoice, configured(), source, **kwargs)
    assert "Next step:" in str(error.value)
    assert provider.requests == []


async def test_empty_files_and_blank_text_files_are_rejected(run, provider, tmp_path):
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    blank_text = tmp_path / "blank.txt"
    blank_text.write_text("  \n")
    whitespace_pdf = tmp_path / "spaces.pdf"
    whitespace_pdf.write_bytes(b"  \n")

    for path in (empty_pdf, blank_text):
        with pytest.raises(ValueError, match="The source is empty"):
            await run(Invoice, configured(), path)
        assert provider.requests == []

    await run(Invoice, configured(), whitespace_pdf)
    assert document(provider)["type"] == "input_file"


async def test_empty_url_bodies_are_rejected_without_a_model_request(run, provider):
    def empty_text(request):
        return httpx.Response(200, content=b"", headers={"content-type": "text/plain"})

    def blank_text(request):
        return httpx.Response(200, content=b" \n", headers={"content-type": "text/plain"})

    def empty_pdf(request):
        return httpx.Response(200, content=b"", headers={"content-type": "application/pdf"})

    for handler in (empty_text, blank_text, empty_pdf):
        provider.requests.clear()
        provider.reply(handler)
        with pytest.raises(ValueError, match="The source is empty"):
            await run(Invoice, configured(), "https://example.com/empty")
        assert [request.method for request in provider.requests] == ["GET"]


@pytest.mark.parametrize(
    "source,media_type,expected",
    [
        (PDF_BYTES, "text/plain", {"type": "input_text", "text": PDF_BYTES.decode()}),
        (PDF_BYTES.decode(), "application/pdf", PDF_FILE),
    ],
    ids=["bytes", "text"],
)
async def test_explicit_media_type_wins(run, provider, source, media_type, expected):
    await run(Invoice, configured(), source, media_type=media_type)
    assert document(provider) == expected


@pytest.mark.parametrize(
    "source,media_type,stored,expected",
    [
        (
            b"Total due: 120.00",
            "Text/Plain; charset=utf-8",
            "text/plain",
            {"type": "input_text", "text": "Total due: 120.00"},
        ),
        (
            b'{"total": 120.00}',
            "Application/JSON; charset=utf-8",
            "application/json",
            {"type": "input_text", "text": '{"total": 120.00}'},
        ),
        (PDF_BYTES, "APPLICATION/PDF", "application/pdf", PDF_FILE),
        (
            PDF_BYTES,
            "  application/pdf ; charset=binary  ",
            "application/pdf",
            PDF_FILE,
        ),
        (
            b"\x89PNG....",
            "Image/PNG; foo=bar",
            "image/png",
            {"type": "input_image", "image_url": "data:image/png;base64,iVBORy4uLi4="},
        ),
    ],
    ids=["text-case-and-charset", "json-case-and-charset", "pdf-case", "pdf-space", "png-params"],
)
async def test_explicit_media_type_ignores_case_space_and_parameters(
    run, provider, source, media_type, stored, expected
):
    assert _content.load(source, media_type).media_type == stored
    await run(Invoice, configured(), source, media_type=media_type)
    assert document(provider) == expected


async def test_url_is_typed_by_content_type_and_fetched_without_credentials(run, provider):
    def page(request):
        assert "authorization" not in request.headers
        headers = {"content-type": "text/html; charset=utf-8"}
        return httpx.Response(200, content=b"<p>hi</p>", headers=headers)

    provider.reply(page, output())
    await run(Invoice, configured(), "https://example.com/page")
    assert document(provider)["text"] == "<p>hi</p>"


@pytest.mark.parametrize(
    "path,content_type,expected",
    [
        ("/invoice.pdf", "text/html", "application/pdf"),
        ("/download", "image/png; charset=binary", "image/png"),
        ("/download", "application/octet-stream", "application/pdf"),
        ("/download", "", "application/pdf"),
    ],
    ids=["extension", "header", "generic-header", "no-header"],
)
async def test_url_is_typed_by_extension_then_header_then_content(
    provider, path, content_type, expected
):
    provider.reply(
        lambda request: httpx.Response(
            200, content=PDF_BYTES, headers={"content-type": content_type}
        )
    )
    url = "https://example.com" + path
    assert _content.load(url, None).media_type == expected
    assert (await _content.load_async(url, None)).media_type == expected


async def test_url_redirects_are_followed(run, provider):
    def redirect(request):
        return httpx.Response(302, headers={"location": "https://example.com/final.txt"})

    def final(request):
        return httpx.Response(200, content=b"Total due: 120.00")

    provider.reply(redirect, final, output())
    await run(Invoice, configured(), "https://example.com/start")
    assert document(provider) == {"type": "input_text", "text": "Total due: 120.00"}


async def test_url_http_error_raises_extraction_error(run, provider):
    provider.reply(None, status=404)
    with pytest.raises(ExtractionError, match="Could not fetch") as error:
        await run(Invoice, configured(), "https://example.com/missing.pdf")
    assert isinstance(error.value.__cause__, httpx.HTTPStatusError)


async def test_url_connection_error_suggests_custom_fetching_without_echoing_the_url(run, provider):
    def unreachable(request):
        raise httpx.ConnectError("private URL: " + str(request.url), request=request)

    provider.reply(unreachable)
    with pytest.raises(ExtractionError) as error:
        await run(Invoice, configured(), "https://example.com/?token=private-token")
    message = str(error.value)
    assert "Could not fetch the source URL (ConnectError)" in message
    assert "Next step:" in message and "pass its bytes" in message
    assert "private-token" not in message
    assert isinstance(error.value.__cause__, httpx.ConnectError)


def _url(value: str) -> httpx.URL:
    return httpx.URL(value)


def test_redirect_targets_stay_on_the_original_host_and_port():
    """Same rules as the Rust port: host, port, scheme, and credentials."""
    allowed = [
        ("http://example.com/a", "https://example.com/b"),
        ("http://example.com/a", "http://example.com/b"),
        ("https://example.com/a", "https://example.com/b"),
        ("http://example.com:8080/a", "http://example.com:8080/b"),
        ("http://example.com:8443/a", "https://example.com:8443/b"),
        ("https://example.com:8443/a", "https://example.com:8443/b"),
        ("http://Example.COM/a", "https://example.com/b"),
        ("http://127.0.0.1:9/a", "http://127.0.0.1:9/b"),
        ("http://[::1]/a", "http://[::1]/b"),
    ]
    for start, nxt in allowed:
        reason = _content._redirect_block_reason(_url(start), _url(nxt))
        assert reason is None, f"{start} -> {nxt} blocked: {reason}"

    blocked = [
        ("https://example.com/a", "http://example.com/b", "downgrade"),
        ("http://example.com/a", "http://evil.test/b", "original host"),
        ("http://example.com/a", "http://example.com.evil.test/b", "original host"),
        ("http://example.com/a", "http://example.com:8080/b", "original port"),
        ("http://example.com:8080/a", "https://example.com/b", "original port"),
        ("http://example.com/a", "https://example.com:8443/b", "original port"),
        ("http://example.com/a", "https://user:pw@example.com/b", "credentials"),
        ("http://example.com/a", "http://user@example.com/b", "credentials"),
        ("http://example.com/a", "http://:pw@example.com/b", "credentials"),
        ("http://example.com/a", "file:///etc/passwd", "http or https"),
        ("http://example.com/a", "javascript:alert(1)", "http or https"),
        ("http:///a", "http://example.com/b", "original host"),
        ("http://example.com/a", "http:///b", "original host"),
        ("http:///a", "http:///b", "original host"),
    ]
    for start, nxt, needle in blocked:
        reason = _content._redirect_block_reason(_url(start), _url(nxt)) or "allowed"
        assert needle in reason, f"{start} -> {nxt} yielded {reason}"


async def _fetch(mode, url, media_type=None):
    if mode == "sync":
        return _content.load(url, media_type)
    return await _content.load_async(url, media_type)


def _chunks(mode, parts, pulled=None):
    """A sync or async body. Async clients reject a sync generator."""

    def mark():
        if pulled is not None:
            pulled["n"] += 1

    if mode == "sync":

        def generate():
            mark()
            yield from parts

        return generate()

    async def generate():
        mark()
        for part in parts:
            yield part

    return generate()


async def _async_chunks(generate):
    for part in generate():
        yield part


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "start,location",
    [
        ("http://example.com/a", "https://example.com/b"),
        ("http://example.com:8443/a", "https://example.com:8443/b"),
        ("https://example.com/a", "/b"),
    ],
)
async def test_same_host_redirects_are_followed_and_carry_no_credentials(
    provider, mode, start, location
):
    def handler(request):
        assert "authorization" not in request.headers
        if request.url.path == "/a":
            return httpx.Response(302, headers={"location": location})
        return httpx.Response(
            200, content=b"Total due: 120.00", headers={"content-type": "text/plain"}
        )

    provider.reply(handler)
    content = await _fetch(mode, start)
    assert content.data == b"Total due: 120.00"
    assert content.media_type == "text/plain"
    assert [request.url.path for request in provider.requests] == ["/a", "/b"]


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_redirect_uses_the_final_path_for_the_media_type(provider, mode):
    def handler(request):
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "/invoice.pdf"})
        return httpx.Response(200, content=PDF_BYTES, headers={"content-type": "text/html"})

    provider.reply(handler)
    content = await _fetch(mode, "https://example.com/start")
    assert content.media_type == "application/pdf"
    assert content.data == PDF_BYTES


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_three_same_host_redirects_are_followed_and_a_fourth_is_not(provider, mode):
    def handler(request):
        hops = {
            "/s0": "/s1",
            "/s1": "/s2",
            "/s2": "/s3.txt",
            "/f0": "/f1",
            "/f1": "/f2",
            "/f2": "/f3",
            "/f3": "/f4.txt",
        }
        nxt = hops.get(request.url.path)
        if nxt:
            return httpx.Response(302, headers={"location": f"https://example.com{nxt}"})
        return httpx.Response(
            200, content=b"Total due: 120.00", headers={"content-type": "text/plain"}
        )

    provider.reply(handler)
    content = await _fetch(mode, "https://example.com/s0")
    assert content.text == "Total due: 120.00"

    provider.requests.clear()
    with pytest.raises(ExtractionError, match="too many redirects") as error:
        await _fetch(mode, "https://example.com/f0")
    assert "Next step:" in str(error.value)
    requested = [request.url.path for request in provider.requests]
    assert requested == ["/f0", "/f1", "/f2", "/f3"]
    assert "/f4.txt" not in requested


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "start,location,needle,hidden",
    [
        (
            "https://example.com/a?token=private-token",
            "http://evil.test/b?private-redirect-token",
            "original host",
            ("private-token", "private-redirect-token"),
        ),
        (
            "https://example.com/a?token=private-token",
            "http://example.com.evil.test/b",
            "original host",
            ("private-token",),
        ),
        (
            "https://example.com/a?token=private-token",
            "https://user:super-secret@example.com/b",
            "credentials",
            ("private-token", "super-secret"),
        ),
        (
            "https://example.com/a?token=private-token",
            "http://:super-secret@example.com/b",
            "credentials",
            ("private-token", "super-secret"),
        ),
        (
            "http://example.com/a?token=private-token",
            "http://example.com:8080/b",
            "original port",
            ("private-token",),
        ),
        (
            "https://example.com/a?token=private-token",
            "http://example.com/b",
            "downgrade",
            ("private-token",),
        ),
        (
            "https://example.com/a?token=private-token",
            "file:///etc/passwd",
            "http or https",
            ("private-token", "passwd"),
        ),
        (
            "https://example.com/a?token=private-token",
            "javascript:alert(1)",
            "InvalidURL",
            ("private-token", "alert"),
        ),
    ],
)
async def test_redirects_off_the_original_host_are_refused(
    provider, mode, start, location, needle, hidden
):
    def handler(request):
        return httpx.Response(302, headers={"location": location})

    provider.reply(handler)
    with pytest.raises(ExtractionError, match="Could not fetch") as error:
        await _fetch(mode, start)
    message = str(error.value)
    assert needle in message
    assert "Next step: Check the URL" in message
    for secret in hidden:
        assert secret not in message
    assert [request.url.path for request in provider.requests] == ["/a"]


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_redirect_loop_is_rejected_without_echoing_the_url(provider, mode):
    def handler(request):
        return httpx.Response(302, headers={"location": "https://example.com/loop"})

    provider.reply(handler)
    with pytest.raises(ExtractionError, match="redirect loop") as error:
        await _fetch(mode, "https://example.com/loop?token=private-token")
    assert "private-token" not in str(error.value)
    assert [request.url.path for request in provider.requests] == ["/loop", "/loop"]


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "location,needle",
    [
        (None, "redirect was not allowed"),
        ("", "redirect was not allowed"),
        ("   ", "redirect was not allowed"),
        # httpx rejects these Location values itself, before a redirect decision.
        ("http://\x00", "RemoteProtocolError"),
        ("http://[::1/nope", "RemoteProtocolError"),
    ],
)
async def test_unusable_redirect_locations_are_rejected(provider, mode, location, needle):
    def handler(request):
        headers = {} if location is None else {"location": location}
        return httpx.Response(302, headers=headers)

    provider.reply(handler)
    with pytest.raises(ExtractionError, match=needle) as error:
        await _fetch(mode, "https://example.com/a?token=private-token")
    message = str(error.value)
    assert "private-token" not in message
    assert "\x00" not in message
    assert [request.url.path for request in provider.requests] == ["/a"]


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "length",
    [
        str(_content.MAX_DOWNLOAD_BYTES + 1),
        "9" * 40,
        f"  {_content.MAX_DOWNLOAD_BYTES + 1} ",
    ],
)
async def test_declared_length_above_the_cap_is_rejected_before_the_body(provider, mode, length):
    pulled = {"n": 0}

    def handler(request):
        return httpx.Response(
            200,
            content=_chunks(mode, [b"x" * 32], pulled),
            headers={"content-type": "application/octet-stream", "content-length": length},
        )

    provider.reply(handler)
    with pytest.raises(ExtractionError, match="50 MiB download limit") as error:
        await _fetch(mode, "https://example.com/huge.bin?token=private-token")
    message = str(error.value)
    assert "Download a smaller file" in message
    assert "private-token" not in message
    assert pulled["n"] == 0


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_chunked_body_is_capped_without_content_length(provider, mode, monkeypatch):
    monkeypatch.setattr(_content, "MAX_DOWNLOAD_BYTES", 8)

    def handler(request):
        if request.url.path == "/over":
            return httpx.Response(
                200,
                content=_chunks(mode, [b"0123", b"456789ab"]),
                headers={"content-type": "text/plain"},
            )
        return httpx.Response(
            200,
            content=_chunks(mode, [b"0123", b"4567"]),
            headers={"content-type": "text/plain"},
        )

    provider.reply(handler)
    content = await _fetch(mode, "https://example.com/exact")
    assert content.data == b"01234567"
    assert content.media_type == "text/plain"

    with pytest.raises(ExtractionError, match="8 bytes download limit") as error:
        await _fetch(mode, "https://example.com/over")
    assert "Download a smaller file" in str(error.value)
    assert "Next step:" in str(error.value)


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_short_content_length_cannot_bypass_the_stream_cap(provider, mode, monkeypatch):
    monkeypatch.setattr(_content, "MAX_DOWNLOAD_BYTES", 8)

    def handler(request):
        return httpx.Response(
            200,
            content=b"0123456789abcdef",
            headers={"content-type": "text/plain", "content-length": "4"},
        )

    provider.reply(handler)
    with pytest.raises(ExtractionError, match="8 bytes download limit"):
        await _fetch(mode, "https://example.com/short")


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_non_numeric_content_length_falls_through_to_the_body(provider, mode):
    def handler(request):
        return httpx.Response(
            200,
            content=b"hello",
            headers={"content-type": "text/plain", "content-length": "nope"},
        )

    provider.reply(handler)
    content = await _fetch(mode, "https://example.com/note")
    assert content.data == b"hello"
    assert content.media_type == "text/plain"


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_invalid_source_url_is_an_extraction_error(mode):
    with pytest.raises(ExtractionError, match="InvalidURL") as error:
        await _fetch(mode, "http://\x00")
    assert "\x00" not in str(error.value)


@pytest.mark.parametrize(
    "data,expected",
    [
        (b"Total due: 120.00", "Total due: 120.00"),
        ("Café 東京".encode(), "Café 東京"),
        (b"\xef\xbb\xbfHello", "Hello"),
        ("Café".encode("utf-16"), "Café"),
        (b"\xfe\xff\x00C\x00a\x00f\x00\xe9", "Café"),
        ("Café".encode("utf-32"), "Café"),
        (b"\x00\x00\xfe\xff\x00\x00\x00C\x00\x00\x00a\x00\x00\x00f\x00\x00\x00\xe9", "Café"),
        (b"", ""),
    ],
    ids=[
        "ascii",
        "utf-8",
        "utf-8-bom",
        "utf-16-le-bom",
        "utf-16-be-bom",
        "utf-32-le-bom",
        "utf-32-be-bom",
        "empty",
    ],
)
def test_text_honors_boms_and_utf8(data, expected):
    assert _content.load(data, "text/plain").text == expected


@pytest.mark.parametrize(
    "media_type,data,expected",
    [
        ("text/plain; charset=iso-8859-1", "Café".encode("latin-1"), "Café"),
        ('text/plain; charset="windows-1252"', "€".encode("cp1252"), "€"),
        ("text/plain; charset=utf-16", "Café".encode("utf-16-le"), "Café"),
        ("text/plain; charset=utf16", "Café".encode("utf-16-le"), "Café"),
        ("text/plain; charset=utf-16le", "Café".encode("utf-16-le"), "Café"),
        ("text/plain; charset=utf-16-le", "Café".encode("utf-16-le"), "Café"),
        ("text/plain; charset=utf-16be", "Café".encode("utf-16-be"), "Café"),
        ("text/plain; charset=utf-16-be", "Café".encode("utf-16-be"), "Café"),
        ("text/plain; charset=utf-32", "Café".encode("utf-32-le"), "Café"),
        ("text/plain; charset=utf32", "Café".encode("utf-32-le"), "Café"),
        ("text/plain; charset=utf-8; boundary=x", b"plain", "plain"),
        ("text/plain; charset=", b"plain", "plain"),
        ("text/plain; boundary=x", b"plain", "plain"),
    ],
)
def test_declared_charset_is_used(media_type, data, expected):
    content = _content.load(data, media_type)
    assert content.media_type == "text/plain"
    assert content.text == expected


def test_bom_overrides_declared_charset():
    data = "Café".encode("utf-16")
    content = _content.load(data, "text/plain; charset=utf-8")
    assert content.text == "Café"


def test_undecodable_text_is_not_replaced():
    content = _content.load(b"hello\xffworld", "text/plain")
    with pytest.raises(ValueError, match="Could not decode") as error:
        _ = content.text
    assert "Next step:" in str(error.value)
    assert "\ufffd" not in str(error.value)


def test_unknown_charset_is_rejected():
    content = _content.load(b"hello", "text/plain; charset=not-a-charset")
    with pytest.raises(ValueError, match="Unknown text charset") as error:
        _ = content.text
    assert "Next step:" in str(error.value)


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_url_charset_decodes_legacy_text(provider, mode):
    def handler(request):
        return httpx.Response(
            200,
            content="Café".encode("latin-1"),
            headers={"content-type": 'text/plain; charset="iso-8859-1"'},
        )

    provider.reply(handler)
    content = await _fetch(mode, "https://example.com/note")
    assert content.media_type == "text/plain"
    assert content.charset == "iso-8859-1"
    assert content.text == "Café"


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_url_utf16_bom_is_text(provider, mode):
    def handler(request):
        return httpx.Response(
            200,
            content="Total due: 120.00".encode("utf-16"),
            headers={"content-type": "application/octet-stream"},
        )

    provider.reply(handler)
    content = await _fetch(mode, "https://example.com/download")
    assert content.media_type == "text/plain"
    assert content.text == "Total due: 120.00"


async def test_extract_sends_decoded_legacy_url_text(run, provider):
    def page(request):
        return httpx.Response(
            200,
            content="Total due: 120.00".encode("latin-1"),
            headers={"content-type": "text/plain; charset=iso-8859-1"},
        )

    provider.reply(page, output())
    await run(Invoice, configured(), "https://example.com/invoice.txt")
    assert document(provider) == {"type": "input_text", "text": "Total due: 120.00"}


def test_extract_rejects_undecodable_text_file(tmp_path):
    path = tmp_path / "invoice.txt"
    path.write_bytes(b"Total due: \xff")
    with pytest.raises(ValueError, match="Could not decode"):
        extract(Invoice, configured(), path)


def test_declared_charset_and_header_edge_cases():
    assert _content._declared_charset(None) is None
    assert _content._declared_charset("; charset=utf-8") == "utf-8"
    assert _content._declared_charset("text/plain; charset=") is None
    assert _content._declared_charset("text/plain; boundary=x") is None
    assert _content._header_media(None) is None
    assert _content._header_media("; charset=utf-8") is None
    assert _content._header_media("application/octet-stream; charset=utf-8") is None
    assert _content._header_media("TEXT/PLAIN; charset=utf-8") == "text/plain"


class _Clock:
    """A monotonic clock that tests can advance without sleeping."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def monotonic(self) -> float:
        return self.now


def _install_clock(monkeypatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(_content.time, "monotonic", clock.monotonic)
    return clock


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_slow_download_stops_at_the_overall_deadline(provider, mode, monkeypatch):
    clock = _install_clock(monkeypatch)

    def handler(request):
        def generate():
            yield b"hello"
            clock.now += _content._URL_DEADLINE_SECONDS
            yield b" world"

        body = generate() if mode == "sync" else _async_chunks(generate)
        return httpx.Response(200, content=body, headers={"content-type": "text/plain"})

    provider.reply(handler)
    with pytest.raises(ExtractionError, match="30 second deadline") as error:
        await _fetch(mode, "https://example.com/slow.txt?token=private-token")
    message = str(error.value)
    assert "Could not fetch the source URL" in message
    assert "custom timeout" in message
    assert "private-token" not in message


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_redirects_count_against_the_download_deadline(provider, mode, monkeypatch):
    clock = _install_clock(monkeypatch)

    def handler(request):
        clock.now += _content._URL_DEADLINE_SECONDS
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "https://example.com/final.txt"})
        return httpx.Response(200, content=b"too late", headers={"content-type": "text/plain"})

    provider.reply(handler)
    with pytest.raises(ExtractionError, match="30 second deadline"):
        await _fetch(mode, "https://example.com/start?token=private-token")
    assert [request.url.path for request in provider.requests] == ["/start"]


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_download_within_the_deadline_succeeds(provider, mode, monkeypatch):
    clock = _install_clock(monkeypatch)

    def handler(request):
        def generate():
            yield b"Total due: "
            clock.now += _content._URL_DEADLINE_SECONDS / 2
            yield b"120.00"

        body = generate() if mode == "sync" else _async_chunks(generate)
        return httpx.Response(200, content=body, headers={"content-type": "text/plain"})

    provider.reply(handler)
    content = await _fetch(mode, "https://example.com/ok.txt")
    assert content.data == b"Total due: 120.00"
    # Halfway through the budget, the next read cannot wait past the deadline.
    assert provider.requests[0].extensions["timeout"]["read"] == pytest.approx(
        _content._URL_DEADLINE_SECONDS / 2
    )


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_timeout_after_the_deadline_reports_the_deadline(provider, mode, monkeypatch):
    clock = _install_clock(monkeypatch)

    def handler(request):
        clock.now += _content._URL_DEADLINE_SECONDS
        raise httpx.ReadTimeout("slow body", request=request)

    provider.reply(handler)
    with pytest.raises(ExtractionError, match="30 second deadline") as error:
        await _fetch(mode, "https://example.com/stall.txt?token=private-token")
    assert "private-token" not in str(error.value)
    assert isinstance(error.value.__cause__, _content._FetchFailure)
    assert isinstance(error.value.__cause__.__cause__, httpx.ReadTimeout)


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_timeout_before_the_deadline_keeps_the_timeout_error(provider, mode, monkeypatch):
    _install_clock(monkeypatch)

    def handler(request):
        raise httpx.ReadTimeout("idle", request=request)

    provider.reply(handler)
    with pytest.raises(ExtractionError, match="ReadTimeout") as error:
        await _fetch(mode, "https://example.com/idle.txt?token=private-token")
    assert "deadline" not in str(error.value)
    assert "private-token" not in str(error.value)
    assert isinstance(error.value.__cause__, httpx.ReadTimeout)
