"""Read a source into bytes and a media type."""

import asyncio
import base64
import codecs
import mimetypes
import os
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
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
# Python's table labels .3gp as audio; Bedrock and the Rust port treat it as video.
_VIDEO_TYPES = {".3gp": "video/3gpp", ".3gpp": "video/3gpp"}
# Windows' built-in table omits .webp, so a path would otherwise fall through to sniffing.
_IMAGE_TYPES = {".webp": "image/webp"}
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
_BOMS = (
    (b"\x00\x00\xfe\xff", "utf-32-be"),
    (b"\xff\xfe\x00\x00", "utf-32-le"),
    (b"\xfe\xff", "utf-16-be"),
    (b"\xff\xfe", "utf-16-le"),
    (b"\xef\xbb\xbf", "utf-8-sig"),
)
_CHARSET_ALIASES = {
    "utf-16": "utf-16-le",
    "utf16": "utf-16-le",
    "utf-32": "utf-32-le",
    "utf32": "utf-32-le",
}
_DECODE_HINT = "Next step: Convert the source to UTF-8 or pass the correct media_type charset."
# ISO-BMFF ``ftyp`` brands. HEIC and AVIF files also list the generic HEIF brands.
_AVIF_BRANDS = frozenset({b"avif", b"avis"})
_HEIC_BRANDS = frozenset({b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"hevm", b"hevs"})
_HEIF_BRANDS = frozenset({b"mif1", b"msf1"})
_M4A_BRANDS = frozenset({b"M4A ", b"M4B ", b"M4P "})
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

    @cached_property
    def base64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    @cached_property
    def data_uri(self) -> str:
        return f"data:{self.media_type};base64,{self.base64}"

    def reuse[T](self, key: str, build: Callable[[], T]) -> T:
        c = self.__dict__.setdefault("_c", {})
        return c[key] if key in c else c.setdefault(key, build())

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

    @property
    def is_empty(self) -> bool:
        """True for zero-length content, or text that is only whitespace."""
        return not self.data or (self.is_text and not self.text.strip())


def load(source: Source, media_type: str | None) -> Content:
    """Read text, a URL, bytes, or a path. An explicit ``media_type`` always wins.

    HTTP(S) URLs use a fresh client so model credentials are not sent. At most
    three redirects are followed, and only to the same host and port. Responses
    larger than ``MAX_DOWNLOAD_BYTES`` (50 MiB) are rejected. Each network wait
    times out after 30 seconds, and the whole download must finish within 30
    seconds.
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
    return _content(_read_path(path), media_type, name=path)


async def load_async(source: Source, media_type: str | None) -> Content:
    """Like :func:`load`, fetching URLs and reading local files without blocking."""
    if _is_url(source):
        with _fetch_errors():
            data, final, header = await _fetch_async(source, MAX_DOWNLOAD_BYTES)
        return _content(data, media_type, name=final.path, header=header)
    if isinstance(source, bytes):
        return _content(source, media_type)
    if isinstance(source, str):
        return _content(source.encode(), media_type or "text/plain")
    path = os.fspath(source)
    data = await asyncio.to_thread(_read_path, path)
    return _content(data, media_type, name=path)


def _read_path(path: str) -> bytes:
    """Read a local file. ``load_async`` runs this in a worker thread."""
    target = Path(path)
    # Windows raises PermissionError when a directory is opened as a file.
    if target.is_dir():
        raise IsADirectoryError(path)
    return target.read_bytes()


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


def _declared_charset(value: str | None) -> str | None:
    if not value:
        return None
    for parameter in value.split(";")[1:]:
        key, separator, raw = parameter.partition("=")
        if separator and key.strip().lower() == "charset":
            return raw.strip().strip("\"'") or None
    return None


def _media_type_essence(media_type: str) -> str:
    """Return the lowercase type/subtype used to classify a media type.

    RFC 9110 media types are case-insensitive. Parameters such as ``charset``
    do not change the type, so they are dropped before classification.
    """
    return media_type.split(";", 1)[0].strip().lower()


def _header_media(header: str | None) -> str | None:
    media = _media_type_essence(header or "")
    return None if media in _GENERIC_TYPES else media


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
    explicit_charset = _declared_charset(media_type)
    header_charset = _declared_charset(header)
    resolved = media_type or _type_from_name(name) or _header_media(header) or _sniff(data)
    if resolved is None:
        raise ValueError("Could not infer the media type; pass media_type explicitly.")
    return Content(data, _media_type_essence(resolved), explicit_charset or header_charset)


def _type_from_name(name: str) -> str | None:
    suffix = Path(name).suffix.lower()
    return (
        _DOCUMENT_TYPES.get(suffix)
        or _VIDEO_TYPES.get(suffix)
        or _IMAGE_TYPES.get(suffix)
        or mimetypes.guess_type(name)[0]
    )


def _sniff(data: bytes) -> str | None:
    """Guess a media type from the content, falling back to plain text for UTF-8."""
    for signature, media_type in _SIGNATURES.items():
        if data.startswith(signature):
            return media_type
    if data.startswith(b"RIFF"):
        return _RIFF_FORMATS.get(data[8:12])
    if data[4:8] == b"ftyp":
        return _iso_bmff_media_type(data)
    if any(data.startswith(bom) for bom, _ in _BOMS):
        return "text/plain"
    try:
        data.decode()
    except UnicodeDecodeError:
        return None
    return "text/plain"


def _decode_text(data: bytes, charset: str | None) -> str:
    encoding = next((name for bom, name in _BOMS if data.startswith(bom)), None)
    if encoding is None:
        label = (charset or "utf-8").strip().strip("\"'").lower()
        encoding = _CHARSET_ALIASES.get(label)
        if encoding is None:
            try:
                encoding = codecs.lookup(label).name
            except LookupError:
                raise ValueError(f"Unknown text charset {charset!r}.\n{_DECODE_HINT}") from None
    try:
        text = data.decode(encoding)
    except UnicodeDecodeError:
        raise ValueError(f"Could not decode as {encoding}.\n{_DECODE_HINT}") from None
    return text[1:] if text.startswith("\ufeff") else text


def _ftyp_brands(data: bytes) -> set[bytes]:
    """Return the major and compatible brands in an ISO-BMFF ``ftyp`` box."""
    brands: set[bytes] = set()
    if len(data) < 12:
        return brands
    brands.add(data[8:12])
    size = int.from_bytes(data[:4], "big")
    if size >= 16:
        end = min(size, len(data))
    elif size == 0:
        end = len(data)
    else:
        return brands
    offset = 16
    while offset + 4 <= end:
        brands.add(data[offset : offset + 4])
        offset += 4
    return brands


def _iso_bmff_media_type(data: bytes) -> str:
    """Classify an ISO-BMFF file from its ``ftyp`` brands.

    Unrecognized brands stay ``video/mp4``, matching earlier detection.
    """
    brands = _ftyp_brands(data)
    if brands & _AVIF_BRANDS:
        return "image/avif"
    if brands & _HEIC_BRANDS:
        return "image/heic"
    if brands & _HEIF_BRANDS:
        return "image/heif"
    if brands & _M4A_BRANDS:
        return "audio/mp4"
    return "video/mp4"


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
