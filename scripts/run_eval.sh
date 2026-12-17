#!/usr/bin/env bash
# Run the navigation benchmarks or start their model server.
set -euo pipefail
CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

show_help() {
  cat <<'EOF'
Usage: scripts/run_eval.sh [all|lhpr_vln_114|multion_2_0] [OPTIONS]
       scripts/run_eval.sh serve [SERVER_OPTIONS]

Use the evaluation environment. Start the model service in a separate shell,
or pass --llm-url to use an existing endpoint. With no benchmark specified,
run LHPR-VLN-114 and all four MultiON 2.0 settings. Select multion_2_0 to
run just those four, or add --setting {3ON_CYL,3ON_NAT,5ON_CYL,5ON_NAT} for one.
Use --check-data to verify episode definitions without a model service.
EOF
}

run_all_multion() {
  local setting
  for setting in 3ON_CYL 3ON_NAT 5ON_CYL 5ON_NAT; do
    python -Bu -m navinone.evaluate multion_2_0 --setting "$setting" "$@"
  done
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
  show_help
  exit 0
fi

# A leading mode selects the workflow; options alone apply to all.
mode=all
if (($#)) && [[ $1 != -* ]]; then
  mode=${1:-all}
  shift
fi

case $mode in
  serve)
    exec python -Bu -m navinone.serve "$@"
    ;;
  lhpr_vln_114)
    exec python -Bu -m navinone.evaluate lhpr_vln_114 "$@"
    ;;
  multion_2_0)
    # With an explicit setting or a help request, call the evaluator once.
    for arg in "$@"; do
      case $arg in
        --setting|--setting=*|-h|--help)
          exec python -Bu -m navinone.evaluate multion_2_0 "$@"
          ;;
      esac
    done
    run_all_multion "$@"
    ;;
  all)
    python -Bu -m navinone.evaluate lhpr_vln_114 "$@"
    run_all_multion "$@"
    ;;
  *)
    printf 'Unknown benchmark: %s (see --help)\n' "$mode" >&2
    exit 2
    ;;
esac
