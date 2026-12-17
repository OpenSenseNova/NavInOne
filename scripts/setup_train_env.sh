#!/usr/bin/env bash
# Create the training environment and fetch the pinned fine-tuning code.
set -euo pipefail
CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python_version=3.10.20
habitat_version=0.3.1
venv="$PWD/.venv/navinone-train"
python_bin="$venv/bin/python"
usage="Usage: bash scripts/setup_train_env.sh [--skip-habitat]"
description="Create .venv/navinone-train using env/requirements-train.txt."
hint="Use --skip-habitat if your training inputs are already rendered."

show_help() {
    printf '%s\n\n%s\n%s\n' "$usage" "$description" "$hint"
    printf 'NAVINONE_BUILD_JOBS sets the Habitat-Sim build parallelism (default: 4).\n'
}

main() {
    local build_habitat=1 arg
    for arg in "$@"; do
        case $arg in
            -h|--help) show_help; return ;;
            --skip-habitat) build_habitat=0 ;;
            *) setup_die "Unknown argument: $arg. $usage" ;;
        esac
    done

    check_prerequisites
    # Use the fine-tuning code pinned by this checkout.
    git submodule update --init --checkout -- third_party/SenseNova-SI
    create_venv
    install_python_packages
    verify_python_packages
    if ((build_habitat)); then
        install_habitat
    fi

    printf '\nEnvironment ready. From the repository root, run:\n'
    printf '  source .venv/navinone-train/bin/activate\n'
}

setup_die() {
    printf 'Environment setup: %s\n' "$*" >&2
    exit 1
}

check_prerequisites() {
    [[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] \
        || setup_die "This environment requires Linux x86_64."
    command -v uv >/dev/null \
        || setup_die "Install uv and put it on PATH; see docs/environment.md."
}

create_venv() {
    local python_home
    unset PYTHONPATH PYTHONHOME
    export PYTHONNOUSERSITE=1
    if [[ ! -e $venv ]]; then
        uv venv --managed-python --python "cpython@$python_version" "$venv"
    fi
    [[ -f "$venv/pyvenv.cfg" && -x $python_bin ]] \
        || setup_die "$venv is not a usable virtual environment."
    [[ $("$python_bin" -B -c 'import platform; print(platform.python_version())') == "$python_version" ]] \
        || setup_die "$venv needs Python $python_version. Move the existing environment aside and retry."
    python_home=$("$python_bin" -B -c 'import sys; print(sys.base_prefix)')
    case "$(realpath -m -- "$python_home")/" in
        "$(realpath -m -- outputs)/"*)
            setup_die "Base Python is under outputs/. Choose a UV_PYTHON_INSTALL_DIR outside outputs/, move $venv aside, and retry."
            ;;
    esac
    export VIRTUAL_ENV="$venv" PATH="$venv/bin:$PATH"
}

install_python_packages() {
    # The requirements include transitive packages. Installing these pins directly
    # lets reruns keep the native packages installed below.
    uv pip install --python "$python_bin" --no-deps --torch-backend cu121 \
        --requirements "env/requirements-train.txt"

    uv pip install --python "$python_bin" --no-deps \
        'flash-attn @ https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl#sha256=c59be18fa934e132e5a405bcca6673af1d9d09a0036a9e081133bc7b7fc2992e'
}

verify_python_packages() {
    "$python_bin" -B - <<'PYTHON'
import torch
import flash_attn_2_cuda

assert torch.version.cuda == "12.1", f"Expected PyTorch CUDA 12.1, got {torch.version.cuda}"
print(f"PyTorch {torch.__version__} (CUDA {torch.version.cuda})")
PYTHON
}

habitat_ready() {
    "$1" -B - "$2" "$3" <<'PY'
from pathlib import Path
import sys
import habitat_sim
import magnum

assert habitat_sim.__version__ == sys.argv[1], habitat_sim.__version__
assert habitat_sim.built_with_bullet, "Habitat-Sim was built without Bullet"
habitat_sim.PathFinder()
magnum.Vector3(0, 0, 0)

outputs = Path(sys.argv[2]).resolve()
for line in Path("/proc/self/maps").read_text().splitlines():
    fields = line.split(maxsplit=5)
    if len(fields) == 6 and Path(fields[5]).is_relative_to(outputs):
        raise RuntimeError(f"Habitat-Sim loaded a library under outputs/: {fields[5]}")
PY
}

install_habitat() (
    local jobs=${NAVINONE_BUILD_JOBS:-4}
    local outputs="$PWD/outputs"
    local source_dir="$outputs/build/habitat-sim-$habitat_version"
    local magnum_dir="$source_dir/build/navinone/deps/magnum-bindings/src/python"
    local -a wheels
    shopt -s nullglob

    if habitat_ready "$python_bin" "$habitat_version" "$outputs" >/dev/null 2>&1; then
        printf 'Habitat-Sim %s and Magnum are already installed.\n' "$habitat_version"
        return
    fi

    [[ $jobs =~ ^[1-9][0-9]*$ ]] || setup_die "NAVINONE_BUILD_JOBS must be a positive integer."
    command -v cmake >/dev/null || setup_die "Install CMake 3.x; see docs/environment.md."
    command -v ninja >/dev/null || setup_die "Install Ninja; see docs/environment.md."

    printf 'Building Habitat-Sim %s with EGL and Bullet (up to %s jobs).\n' "$habitat_version" "$jobs"
    mkdir -p -- "$(dirname -- "$source_dir")"
    if [[ ! -e $source_dir ]]; then
        git clone --branch "v$habitat_version" --depth 1 \
            https://github.com/facebookresearch/habitat-sim.git "$source_dir"
    fi
    cd -- "$source_dir"
    [[ -e .git && "$(git rev-parse HEAD)" == "$(git rev-parse "refs/tags/v$habitat_version")" ]] \
        || setup_die "$source_dir is not at tag v$habitat_version."
    git submodule update --init --recursive --jobs "$jobs"

    "$python_bin" setup.py --no-update-submodules --skip-install-magnum \
        --headless --with-bullet --no-lto --build-type Release \
        build_ext --build-temp build/navinone --parallel "$jobs" build_py bdist_wheel --skip-build

    wheels=("$source_dir"/dist/habitat_sim-"$habitat_version"-*.whl)
    [[ ${#wheels[@]} -eq 1 && -f "$magnum_dir/setup.py" ]] \
        || setup_die "Could not find the Habitat-Sim wheel and generated Magnum package."
    uv pip install --python "$python_bin" --no-deps --no-build-isolation --reinstall \
        "${wheels[0]}" "$magnum_dir"
    habitat_ready "$python_bin" "$habitat_version" "$outputs"
)

main "$@"
