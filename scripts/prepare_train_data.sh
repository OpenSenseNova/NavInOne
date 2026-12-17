#!/usr/bin/env bash
# Turn rendered trajectories and panoramas into QA and a training mixture.
set -euo pipefail
CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

show_help() {
  cat <<'EOF'
Usage: scripts/prepare_train_data.sh [OPTIONS]

Generate QA from rendered trajectories and panoramas, then assemble the training mixture.
Run in the training environment.

  --generation-root DIR  Trajectories and panoramas (default: outputs/data/generation)
  --output DIR           Parent of qa/ and training-mix/ (default: outputs/data)
  --workers N            QA workers (default: 12)
  --subset N             Allow partial trajectories and use up to N QA rows per training stream
EOF
}

require_value() {
  if (($# < 2)) || [[ -z $2 || $2 == -* ]]; then
    printf 'Missing value for %s\n' "$1" >&2
    exit 2
  fi
}

require_positive_integer() {
  require_value "$@"
  if [[ ! $2 =~ ^[1-9][0-9]*$ ]]; then
    printf '%s requires a positive integer\n' "$1" >&2
    exit 2
  fi
}

generation_root=outputs/data/generation
output=outputs/data
workers=12
subset=

while (($#)); do
  case $1 in
    -h|--help) show_help; exit 0 ;;
    --generation-root) require_value "$@"; generation_root=$2 ;;
    --output) require_value "$@"; output=$2 ;;
    --workers) require_positive_integer "$@"; workers=$2 ;;
    --subset) require_positive_integer "$@"; subset=$2 ;;
    *)
      printf 'Unknown option: %s (see --help)\n' "$1" >&2
      exit 2
      ;;
  esac
  shift 2
done

qa_dir="$output/qa"
mix_dir="$output/training-mix"
for dir in "$qa_dir" "$mix_dir"; do
  if [[ -e $dir || -L $dir ]]; then
    printf 'Output already exists: %s. Choose a fresh --output directory.\n' "$dir" >&2
    exit 2
  fi
done

qa_options=()
mix_options=()
if [[ -n $subset ]]; then
  qa_options=(--subset)
  mix_options=(--subset "$subset")
fi

# Generate QA from rendered inputs, then assemble the mixture from those QA files.
python -Bu -m navinone.data_generation.gen_joint_nav_qa \
  --output "$qa_dir" --generation-root "$generation_root" --workers "$workers" "${qa_options[@]}"
exec python -Bu -m navinone.prepare_data \
  --qa "$qa_dir" --output "$mix_dir" "${mix_options[@]}"
