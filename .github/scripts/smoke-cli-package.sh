#!/usr/bin/env bash
# Check a CLI archive produced by package-cli.sh: contents, checksum, and that
# the packaged binary runs. Used by Rust CI on pull requests. Does not publish.

set -euo pipefail

if [ -z "${TARGET:-}" ] || [ -z "${VERSION:-}" ]; then
  echo "TARGET and VERSION are required" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

bin_name="openextract"
ext="tar.gz"
case "$TARGET" in
  x86_64-unknown-linux-musl | aarch64-unknown-linux-musl) ;;
  x86_64-apple-darwin | aarch64-apple-darwin) ;;
  x86_64-pc-windows-msvc)
    bin_name="openextract.exe"
    ext="zip"
    ;;
  *)
    echo "unsupported target: ${TARGET}" >&2
    exit 1
    ;;
esac

archive="dist/openextract-${VERSION}-${TARGET}.${ext}"
if [ ! -f "$archive" ]; then
  echo "missing archive: ${archive}" >&2
  ls -la dist >&2 || true
  exit 1
fi

extract="$(mktemp -d)"
cleanup() {
  rm -rf "$extract"
}
trap cleanup EXIT

if [ "$ext" = "zip" ]; then
  if python3 -c 'import sys' >/dev/null 2>&1; then
    py=python3
  elif python -c 'import sys' >/dev/null 2>&1; then
    py=python
  else
    echo "python is required to inspect the Windows zip" >&2
    exit 1
  fi
  listing="$("$py" - "$archive" <<'PY'
import sys
import zipfile

with zipfile.ZipFile(sys.argv[1]) as zf:
    for name in sorted(zf.namelist()):
        print(name)
PY
)"
  "$py" - "$archive" "$extract" <<'PY'
import sys
import zipfile

archive, dest = sys.argv[1:]
with zipfile.ZipFile(archive) as zf:
    zf.extractall(dest)
PY
else
  listing="$(tar -tzf "$archive" | sed 's#^\./##' | sort)"
  tar -xzf "$archive" -C "$extract"
fi

expected="$(printf '%s\n' LICENSE "$bin_name" | sort)"
if [ "$listing" != "$expected" ]; then
  echo "unexpected archive contents:" >&2
  printf '%s\n' "$listing" >&2
  exit 1
fi

if ! cmp -s LICENSE "${extract}/LICENSE"; then
  echo "archive LICENSE does not match the repository LICENSE" >&2
  exit 1
fi

if [ ! -f "${extract}/${bin_name}" ]; then
  echo "missing packaged binary: ${bin_name}" >&2
  exit 1
fi

if [ "$ext" != "zip" ] && [ ! -x "${extract}/${bin_name}" ]; then
  echo "packaged binary is not executable: ${bin_name}" >&2
  exit 1
fi

# Match the release attach job: one SHA256SUMS file covering the archives.
(
  cd dist
  sha256sum "openextract-${VERSION}-${TARGET}.${ext}" | LC_ALL=C sort -k2 > SHA256SUMS
  sha256sum -c SHA256SUMS
)

output="$("${extract}/${bin_name}" --list-providers)"
printf '%s\n' "$output" | grep -q '"prefix"'
python3 - "$output" <<'PY'
import json
import sys

providers = json.loads(sys.argv[1])
if not isinstance(providers, list) or not providers:
    raise SystemExit("packaged CLI --list-providers did not return a provider list")
if not any(isinstance(item, dict) and item.get("prefix") == "openai" for item in providers):
    raise SystemExit("packaged CLI --list-providers did not include openai")
PY

echo "smoke-tested ${archive}"
