#!/bin/bash
# the loom — SessionStart hook for Claude Code on the web.
#
# installs the python dependencies (numpy) that the CPU validator and the
# stockham fft reference need, so tests and linters run in web sessions.
# synchronous: the session waits until deps are ready (no race conditions).
set -euo pipefail

# only do work in the remote (web) environment; local runs are a no-op.
if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-"$(dirname "$0")/../.."}"

echo "the loom :: installing python deps (numpy) ..."
python3 -m pip install --quiet --disable-pip-version-check -r requirements.txt
echo "the loom :: deps ready."
