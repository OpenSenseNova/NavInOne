#!/usr/bin/env bash
# Prepare scenes and benchmark assets for training or evaluation.
set -euo pipefail
CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

exec python -Bu -m navinone.download_data "$@"
