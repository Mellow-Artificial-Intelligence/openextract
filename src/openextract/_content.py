"""Read a source into bytes and a media type."""

import base64
import codecs
import mimetypes
import os
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

import httpx

from .exceptions import ExtractionError

type Source = str | os.PathLike[str] | bytes

PROMPT = "Extract the requested information from this file."

# Office and OpenDocument types, which Python's built-in table only partly covers.
DOCUMENT_EXTENSIONS = {
    "application/pdf": ".pdf",
    "application/rtf": ".rtf",
    "application/msword": ".doc",
    "application/vnd.ms-excel": ".xls",
    "application/vnd.ms-powerpoint": ".ppt",
    "application/vnd.oasis.opendocument.presentation": ".odp",
    "application/vnd.oasis.opendocument.spreadsheet": ".ods",
    "application/vnd.oasis.opendocument.text": ".odt",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.template": ".dotx",
}
_DOCUMENT_TYPES = {extension: media for media, extension in DOCUMENT_EXTENSIONS.items()}
_TEXT_TYPES = {"application/json", "application/xml", "application/javascript"}
_GENERIC_TYPES = {"", "application/octet-stream", "binary/octet-stream"}
# Leading bytes, used when neither a file name nor a header names the type.
_SIGNATURES = {
    b"%PDF": "application/pdf",
    b"\x89PNG": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"GIF8": "image/gif",
    b"ID3": "audio/mpeg",
    b"fLaC": "audio/flac",
    b"OggS": "audio/ogg",
}
_RIFF_FORMATS = {b"WEBP": "image/webp", b"WAVE": "audio/wav"}
# Longer signatures first so a UTF-32 BOM is not read as UTF-16.
_BOMS = (
    (b"\x00\x00\xfe\xff", "utf-32-be"),
    (b"\xff\xfe\x00\x00", "utf-32-le"),
    (b"\xfe\xff", "utf-16-be"),
    (b"\xff\xfe", "utf-16-le"),
    (b"\xef\xbb\xbf", "utf-8-sig"),
)
_DECODE_HINT = (
    "Next step: Convert the source to UTF-8, or pass media_type with the correct "
    'charset, for example media_type="text/plain; charset=windows-1252".'
)
# HTTPX applies this to each connect, read, write, or pool wait, not to the
# download as a whole. A peer that keeps sending data can otherwise run forever.
_URL_TIMEOUT_SECONDS = 30.0
# Wall-clock budget for the whole source download, including redirects.
_URL_DEADLINE_SECONDS = 30.0
# Largest source-URL response that will be buffered. Content-Length above this
# is rejected before the body is read. The body is always streamed, so a missing
# or short length cannot exceed the cap either.
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
# Same-host redirects followed after the original source request.
_MAX_SOURCE_REDIRECTS = 3
_MIB = 1024 * 1024


@dataclass(frozen=True)
class Content:
    """A loaded source and the encodings providers ask for."""

    data: bytes
    media_type: str
    charset: str | None = None

    @property
    def base64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    @property
    def data_uri(self) -> str:
        return f"data:{self.media_type};base64,{self.base64}"

    @property
    def is_text(self) -> bool:
        return self.media_type.startswith("text/") or self.media_type in _TEXT_TYPES

    @property
    def is_image(self) -> bool:
        return self.media_type.startswith("image/")

    @property
    def is_pdf(self) -> bool:
        return self.media_type == "application/pdf"

    @property
    def text(self) -> str:
        return _decode_text(self.data, self.charset)


def load(source: Source, media_type: str | None) -> Content:
    """Read text, a URL, bytes, or a path. An explicit ``media_type`` always wins.

    HTTP(S) URLs use a fresh client so model credentials are not sent. At most
    three redirects are followed, and only to the same host and port. Responses
    larger than ``MAX_DOWNLOAD_BYTES`` (50 MiB) are rejected. Each network wait
    times out after 30 seconds, and the whole download must finish within 30
    seconds.

    Text is decoded from a byte order mark when one is present, otherwise from
    a charset in ``media_type`` or the URL ``Content-Type``, otherwise as UTF-8.
    Undecodable text raises ``ValueError`` instead of substituting characters.
    """
    if _is_url(source):
        with _fetch_errors():
            data, final, header = _fetch_sync(source, MAX_DOWNLOAD_BYTES)
        return _content(data, media_type, name=final.path, header=header)
    if isinstance(source, bytes):
        return _content(source, media_type)
    if isinstance(source, str):
        return _content(source.encode(), media_type or "text/plain")
    path = os.fspath(source)
    return _content(Path(path).read_bytes(), media_type, name=path)


async def load_async(source: Source, media_type: str | None) -> Content:
    """Like :func:`load`, fetching URLs without blocking. Local files are read synchronously."""
    if not _is_url(source):
        return load(source, media_type)
    with _fetch_errors():
        data, final, header = await _fetch_async(source, MAX_DOWNLOAD_BYTES)
    return _content(data, media_type, name=final.path, header=header)


def _is_url(source: Source) -> TypeGuard[str]:
    return isinstance(source, str) and source.startswith(("http://", "https://"))


class _FetchFailure(Exception):
    """A source URL was refused. ``detail`` is safe to show; it never includes the URL."""

    def __init__(self, detail: str, *, size_limit: bool = False) -> None:
        super().__init__(detail)
        self.detail = detail
        self.size_limit = size_limit


def _fetch_sync(url: str, max_bytes: int) -> tuple[bytes, httpx.URL, str | None]:
    original = httpx.URL(url)
    current = original
    history: list[httpx.URL] = []
    deadline = time.monotonic() + _URL_DEADLINE_SECONDS
    try:
        with httpx.Client(follow_redirects=False, timeout=_URL_TIMEOUT_SECONDS) as client:
            while True:
                timeout = min(_URL_TIMEOUT_SECONDS, _seconds_left(deadline))
                with client.stream("GET", current, timeout=timeout) as response:
                    history.append(response.url)
                    if response.is_redirect:
                        current = _redirect_target(original, history, response)
                        continue
                    response.raise_for_status()
                    data = _read_sync(response, max_bytes, deadline)
                    return data, response.url, response.headers.get("content-type")
    except httpx.TimeoutException as exc:
        _raise_if_deadline_passed(deadline, exc)
        raise


async def _fetch_async(url: str, max_bytes: int) -> tuple[bytes, httpx.URL, str | None]:
    original = httpx.URL(url)
    current = original
    history: list[httpx.URL] = []
    deadline = time.monotonic() + _URL_DEADLINE_SECONDS
    try:
        async with httpx.AsyncClient(
            follow_redirects=False, timeout=_URL_TIMEOUT_SECONDS
        ) as client:
            while True:
                timeout = min(_URL_TIMEOUT_SECONDS, _seconds_left(deadline))
                async with client.stream("GET", current, timeout=timeout) as response:
                    history.append(response.url)
                    if response.is_redirect:
                        current = _redirect_target(original, history, response)
                        continue
                    response.raise_for_status()
                    data = await _read_async(response, max_bytes, deadline)
                    return data, response.url, response.headers.get("content-type")
    except httpx.TimeoutException as exc:
        _raise_if_deadline_passed(deadline, exc)
        raise


def _redirect_target(
    original: httpx.URL, history: list[httpx.URL], response: httpx.Response
) -> httpx.URL:
    """Return the next URL to follow, or raise ``_FetchFailure``."""
    if len(history) > _MAX_SOURCE_REDIRECTS:
        raise _FetchFailure("too many redirects")
    location = response.headers.get("location")
    nxt = _resolve_location(response.url, location) if location is not None else None
    if nxt is None:
        raise _FetchFailure("redirect was not allowed")
    if any(previous == nxt for previous in history):
        raise _FetchFailure("redirect loop")
    if reason := _redirect_block_reason(original, nxt):
        raise _FetchFailure(reason)
    return nxt


def _resolve_location(current: httpx.URL, location: str) -> httpx.URL | None:
    text = location.strip()
    if not text:
        return None
    # httpx rejects some Location values before this runs. Ones it accepts are joined.
    return current.join(text)


def _redirect_block_reason(original: httpx.URL, nxt: httpx.URL) -> str | None:
    """Why a redirect target is refused, if it is. Compared with the original URL."""
    if nxt.scheme not in ("http", "https"):
        return "redirect target must use http or https"
    if nxt.username or nxt.password:
        return "redirect target must not include credentials"
    original_host = (original.host or "").lower()
    next_host = (nxt.host or "").lower()
    if original_host == "" or original_host != next_host:
        return "redirect target must stay on the original host"
    if (original.scheme, nxt.scheme) == ("https", "http"):
        return "redirect must not downgrade from https"
    original_port = _default_port(original)
    next_port = _default_port(nxt)
    if original.scheme == nxt.scheme:
        if original_port != next_port:
            return "redirect target must stay on the original port"
        return None
    # http -> https. Default ports (80 to 443) or an unchanged explicit port.
    if (original_port == 80 and next_port == 443) or original_port == next_port:
        return None
    return "redirect target must stay on the original port"


def _default_port(url: httpx.URL) -> int:
    if url.port is not None:
        return url.port
    if url.scheme == "https":
        return 443
    return 80


def _split_media_type(value: str | None) -> tuple[str | None, str | None]:
    """Return the type and charset from a media type or Content-Type value."""
    if value is None:
        return None, None
    media, _, rest = value.partition(";")
    media = media.strip() or None
    charset = None
    for parameter in rest.split(";"):
        key, separator, raw = parameter.partition("=")
        if separator and key.strip().lower() == "charset":
            charset = raw.strip().strip("\"'") or None
            break
    return media, charset


def _media_type_essence(media_type: str) -> str:
    """Return the lowercase type/subtype used to classify a media type.

    RFC 9110 media types are case-insensitive. Parameters such as ``charset``
    do not change the type, so they are dropped before classification.
    """
    return media_type.split(";", 1)[0].strip().lower()


def _header_media(header: str | None) -> str | None:
    if header is None:
        return None
    media = _media_type_essence(header)
    if media in _GENERIC_TYPES:
        return None
    return media


def _read_sync(response: httpx.Response, max_bytes: int, deadline: float) -> bytes:
    _reject_declared_length(response, max_bytes)
    body = bytearray()
    _cap_read_timeout(response, deadline)
    for chunk in response.iter_bytes():
        _add_chunk(body, chunk, max_bytes)
        _cap_read_timeout(response, deadline)
    return bytes(body)


async def _read_async(response: httpx.Response, max_bytes: int, deadline: float) -> bytes:
    _reject_declared_length(response, max_bytes)
    body = bytearray()
    _cap_read_timeout(response, deadline)
    async for chunk in response.aiter_bytes():
        _add_chunk(body, chunk, max_bytes)
        _cap_read_timeout(response, deadline)
    return bytes(body)


def _seconds_left(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise _deadline_exceeded()
    return left


def _cap_read_timeout(response: httpx.Response, deadline: float) -> None:
    """Keep the next body read from waiting past the overall deadline."""
    response.request.extensions["timeout"]["read"] = min(
        _URL_TIMEOUT_SECONDS, _seconds_left(deadline)
    )


def _raise_if_deadline_passed(deadline: float, exc: httpx.TimeoutException) -> None:
    if time.monotonic() >= deadline:
        raise _deadline_exceeded() from exc


def _deadline_exceeded() -> _FetchFailure:
    return _FetchFailure(f"download exceeded the {_URL_DEADLINE_SECONDS:g} second deadline")


def _reject_declared_length(response: httpx.Response, max_bytes: int) -> None:
    raw = response.headers.get("content-length")
    if raw is None:
        return
    text = raw.strip()
    if text.isdigit() and int(text) > max_bytes:
        raise _download_too_large(max_bytes)


def _add_chunk(body: bytearray, chunk: bytes, max_bytes: int) -> None:
    if len(chunk) > max_bytes - len(body):
        raise _download_too_large(max_bytes)
    body.extend(chunk)


def _download_too_large(max_bytes: int) -> _FetchFailure:
    return _FetchFailure(
        f"response exceeds the {_limit_label(max_bytes)} download limit",
        size_limit=True,
    )


def _limit_label(max_bytes: int) -> str:
    if max_bytes % _MIB:
        return f"{max_bytes} bytes"
    return f"{max_bytes // _MIB} MiB"


def _content(
    data: bytes, media_type: str | None, *, name: str = "", header: str | None = None
) -> Content:
    """Prefer the explicit type, then the file extension, the header, and the leading bytes."""
    _, explicit_charset = _split_media_type(media_type)
    _, header_charset = _split_media_type(header)
    resolved = media_type or _type_from_name(name) or _header_media(header) or _sniff(data)
    if resolved is None:
        raise ValueError("Could not infer the media type; pass media_type explicitly.")
    return Content(data, _media_type_essence(resolved), explicit_charset or header_charset)


def _type_from_name(name: str) -> str | None:
    return _DOCUMENT_TYPES.get(Path(name).suffix.lower()) or mimetypes.guess_type(name)[0]


def _sniff(data: bytes) -> str | None:
    """Guess a media type from the content, falling back to plain text for a BOM or UTF-8."""
    for signature, media_type in _SIGNATURES.items():
        if data.startswith(signature):
            return media_type
    if data.startswith(b"RIFF"):
        return _RIFF_FORMATS.get(data[8:12])
    if data[4:8] == b"ftyp":
        return "video/mp4"
    if _bom_encoding(data) is not None:
        return "text/plain"
    try:
        data.decode()
    except UnicodeDecodeError:
        return None
    return "text/plain"


def _bom_encoding(data: bytes) -> str | None:
    for signature, encoding in _BOMS:
        if data.startswith(signature):
            return encoding
    return None


def _codec_name(charset: str) -> str:
    label = charset.strip().strip("\"'").lower()
    # WHATWG maps the utf-16 label to UTF-16LE when the payload has no BOM.
    if label in {"utf-16", "utf16"}:
        return "utf-16-le"
    if label in {"utf-16le", "utf-16-le"}:
        return "utf-16-le"
    if label in {"utf-16be", "utf-16-be"}:
        return "utf-16-be"
    if label in {"utf-32", "utf32"}:
        return "utf-32-le"
    try:
        return codecs.lookup(label).name
    except LookupError:
        raise ValueError(f"Unknown text charset {charset!r}.\n{_DECODE_HINT}") from None


def _decode_text(data: bytes, charset: str | None) -> str:
    """Decode text using a BOM, then a declared charset, then UTF-8. Never replace bytes."""
    encoding = _bom_encoding(data) or (_codec_name(charset) if charset else "utf-8")
    try:
        text = data.decode(encoding)
    except UnicodeDecodeError:
        raise ValueError(
            f"Could not decode the text source as {encoding}.\n{_DECODE_HINT}"
        ) from None
    if text.startswith("\ufeff"):
        return text[1:]
    return text


@contextmanager
def _fetch_errors() -> Generator[None]:
    try:
        yield
    except _FetchFailure as exc:
        raise ExtractionError(_fetch_message(exc.detail, size_limit=exc.size_limit)) from exc
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        detail = type(exc).__name__
        if isinstance(exc, httpx.HTTPStatusError):
            detail = f"HTTP {exc.response.status_code}"
        raise ExtractionError(_fetch_message(detail)) from exc


def _fetch_message(detail: str, *, size_limit: bool = False) -> str:
    if size_limit:
        step = (
            "Next step: Download a smaller file, or fetch the URL with your own HTTP client "
            "and pass its bytes to extract()."
        )
    else:
        step = (
            "Next step: Check the URL and network access. If the source needs authentication "
            "or a custom timeout, download it with your own HTTP client "
            "and pass its bytes to extract()."
        )
    return f"Could not fetch the source URL ({detail}).\n{step}"
