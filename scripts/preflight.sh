#!/usr/bin/env bash
# Observational preflight (see harness/preflight.py). Does not run purge.
#   scripts/preflight.sh [--model REPO ...] [--cold] [--no-sudo] [--json]
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --frozen --quiet python -m harness.preflight "$@"
