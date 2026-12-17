#!/usr/bin/env bash
# Render training trajectories, RGB frames, and panoramas.
set -euo pipefail
CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

show_help() {
  cat <<'EOF'
Usage: scripts/generate_train_trajectories.sh [all|GROUP] [OPTIONS]

Generate trajectories, RGB observations, and panoramas in the training environment.
GROUP can be lhpr_vln_original, lhpr_vln_added, multion_original, or multion_added.
Omit GROUP to run all four. Options include --gpu, --scene, --episode, --limit,
and --output (default: outputs/data/generation).

Example: bash scripts/generate_train_trajectories.sh lhpr_vln_original --limit 1 \
  --output outputs/smoke/trajectories
EOF
}

case "${1:-all}" in
  -h|--help)
    show_help
    exit 0
    ;;
  lhpr_vln_original|lhpr_vln_added|multion_original|multion_added)
    exec python -Bu -m navinone.generate_trajectories "$1" --panoramas "${@:2}"
    ;;
  all)
    if (($#)); then shift; fi
    ;;
  -*)
    ;;
  *)
    printf 'Unknown trajectory group: %s (see --help)\n' "$1" >&2
    exit 2
    ;;
esac

for group in lhpr_vln_original lhpr_vln_added multion_original multion_added; do
  python -Bu -m navinone.generate_trajectories "$group" --panoramas "$@"
done
