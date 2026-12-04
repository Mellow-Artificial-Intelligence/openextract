#!/usr/bin/env bash
# Wait until the newest GitHub Actions run of a workflow for $SHA has succeeded.
# Used by .github/workflows/release.yml before publishing.
#
# Usage: wait-for-workflow.sh <workflow-file> <title> [failure-detail]

set -euo pipefail

workflow="${1:?workflow file}"
title="${2:?title}"
detail="${3:-}"
sha="${SHA:?}"
attempts="${ATTEMPTS:-60}"
sleep_seconds="${SLEEP_SECONDS:-30}"

if [ -z "${GITHUB_REPOSITORY:-}" ]; then
  echo "GITHUB_REPOSITORY is required" >&2
  exit 1
fi

for attempt in $(seq 1 "$attempts"); do
  # gh --jq prints JSON strings, so "\t" stays a backslash-t and the word
  # "completed" is wrapped in quotes. Pipe through jq -r so the shell can
  # split real tabs. A JSON string never matches status=completed, and the
  # wait would time out after Rust CI had already passed.
  line=$(gh run list \
    --repo "$GITHUB_REPOSITORY" \
    --workflow "$workflow" \
    --commit "$sha" \
    --limit 1 \
    --json status,conclusion,url \
    | jq -r '.[0] | [(.status // "missing"), (.conclusion // "-"), (.url // "-")] | @tsv')
  IFS=$'\t' read -r status conclusion url <<< "$line"
  echo "${title} attempt ${attempt}: status=${status} conclusion=${conclusion} ${url}"
  case "$status" in
    completed)
      if [ "$conclusion" = "success" ]; then
        exit 0
      fi
      echo "::error title=${title} ${conclusion}::${detail:+${detail} }${title} finished with ${conclusion} for ${sha}. ${url}"
      exit 1
      ;;
  esac
  if [ "$attempt" -lt "$attempts" ]; then
    sleep "$sleep_seconds"
  fi
done

echo "::error title=Timed out waiting for ${title}::No successful ${title} run appeared for ${sha} within $((attempts * sleep_seconds / 60)) minutes."
exit 1
