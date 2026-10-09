#!/usr/bin/env bash
# Pin the official HiAgent author code as a git submodule (see
# docs/AUTHOR_CODE_PROVENANCE.md). A submodule records a reference and commit,
# not a copy of the source, which matters because HiAgent declares no license.
#
# This downloads third-party code from GitHub. Review it before running any of
# it; this script only fetches and pins, it never executes the fetched code.
#
# APC is intentionally absent: no official author code was found. The only
# public APC repository is a third-party reimplementation.
set -euo pipefail
cd "$(dirname "$0")/.."

HIAGENT_URL="https://github.com/HiAgent2024/HiAgent.git"
HIAGENT_SHA="cebdd8e4eacec1a532ce2c0041db8902217b90ba"
DEST="third_party/HiAgent"

if [[ ! -d "$DEST/.git" && ! -f "$DEST/.git" ]]; then
  git submodule add "$HIAGENT_URL" "$DEST"
fi
git -C "$DEST" fetch --quiet origin
git -C "$DEST" checkout --quiet "$HIAGENT_SHA"
git add .gitmodules "$DEST"

echo "Pinned $DEST at $HIAGENT_SHA."
echo "Commit with: git commit -m 'pin HiAgent author code (submodule) at $HIAGENT_SHA'"
echo "Run it per docs/AUTHOR_CODE_PROVENANCE.md (Python 3.8.18 + AgentBoard + OPENAI_API_KEY; CUDA per its README)."
