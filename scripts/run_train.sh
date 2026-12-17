#!/usr/bin/env bash
# Launch joint LHPR-VLN and MultiON training in the training environment.
# Use --help for all options or --check to validate without launching.
set -euo pipefail
CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

exec python -Bu -m navinone.train "$@"
