#!/bin/bash
# AquaGuard — API launcher
# Usage: ./run_api.sh
# Run from the aquaguard/ project root.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

source .venv/bin/activate
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
