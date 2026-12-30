# Security Policy

## Supported Versions

Only the latest release receives security fixes.

## Reporting a Vulnerability

Report security issues privately through GitHub's
[Report a vulnerability](https://github.com/Mellow-Artificial-Intelligence/openextract/security/advisories/new)
form (the repository Security tab, then Report a vulnerability). Please do not
open a public issue.

**Please include:**
- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Any suggested fixes (optional)

We will acknowledge receipt within 48 hours and aim to provide a fix within 7 days for critical issues.

## Dependency scanning

The Dependency audit workflow checks `uv.lock` and `rust/Cargo.lock` for known
advisories on pull requests, on pushes to `main`, and weekly. Python upgrades
stay manual behind the `exclude-newer` embargo in `pyproject.toml`.

## URL inputs

When `source` is an `http://` or `https://` URL, openextract downloads it with
its own HTTPX client. Each connect, read, write, or pool wait times out after
30 seconds, and the whole download, including redirects, must finish within 30
seconds. A server that sends data slowly cannot keep the download open past
that deadline. Model credentials are not sent.
Downloads are capped at 50 MiB: `Content-Length` is rejected before the body is
read, and the body is streamed so a missing or short header cannot exceed the
cap. At most three redirects are followed, and only to the same host and port.
An `http` to `https` upgrade on the default ports is allowed. Redirects that
change host, change port, downgrade `https` to `http`, include credentials, use
another scheme, or loop are rejected.

The initial URL is not checked for private or internal addresses. If URLs come
from untrusted users, validate them yourself, or download the content with your
own client and pass the bytes to `extract()`.

## Release artifacts

The next release signs build provenance for the Python wheel and source
distribution and for each CLI archive after those files are built. Download
the files, then verify them with the [GitHub CLI](https://cli.github.com/):

```bash
# Python distributions from PyPI
VERSION=X.Y.Z
python -m pip download "openextract==${VERSION}" --no-deps --dest dist
gh attestation verify "dist/openextract-${VERSION}-py3-none-any.whl" \
  --repo Mellow-Artificial-Intelligence/openextract \
  --signer-workflow Mellow-Artificial-Intelligence/openextract/.github/workflows/release.yml
gh attestation verify "dist/openextract-${VERSION}.tar.gz" \
  --repo Mellow-Artificial-Intelligence/openextract \
  --signer-workflow Mellow-Artificial-Intelligence/openextract/.github/workflows/release.yml

# CLI archive from the GitHub release
TAG=vX.Y.Z
ASSET="openextract-${TAG#v}-x86_64-unknown-linux-musl.tar.gz"
curl -fsSLO "https://github.com/Mellow-Artificial-Intelligence/openextract/releases/download/${TAG}/${ASSET}"
gh attestation verify "${ASSET}" \
  --repo Mellow-Artificial-Intelligence/openextract \
  --signer-workflow Mellow-Artificial-Intelligence/openextract/.github/workflows/release.yml
```

`--signer-workflow` requires the attestation to come from this repository's
release workflow. CLI archives can also be checked against the release
`SHA256SUMS` file, as described in [rust/README.md](rust/README.md). An
attestation records where and how a file was built. Review the source and
the release notes before trusting a download.

## Model requests

All provider requests use HTTPX. Model credentials are attached to individual
model requests and are not sent when fetching source URLs. Provider redirects
are rejected, including when an injected HTTPX client enables redirects.
Caller-owned clients are used only for model requests and are not closed.

Configure credentials using `Model(api_key=...)`, headers, or the documented
environment variables. Base URLs cannot contain credentials, query strings, or
fragments. Model errors include selected upstream error messages, codes, and finish
reasons. Known configured credentials and standard request authentication headers
are redacted from these messages and error attributes; entire response bodies are
not dumped into messages. Provider messages can contain input data. Validation
retry feedback omits raw input values. Chained exceptions can still contain
request, response, or validation data; handle them appropriately in logs.
