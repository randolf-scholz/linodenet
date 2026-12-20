#!/usr/bin/env just --justfile
set minimum-version := "1.59.0"
set shell := ["sh", "-cu"]
set script-interpreter := ["bash", "-euo", "pipefail"]
set positional-arguments

mod docs

export TOX_PARALLEL := env("TOX_PARALLEL", "auto")
export TOX_CPUS_PER_WORKER := env("TOX_CPUS_PER_WORKER", "2")
export PROJECT_ROOT := canonicalize(justfile_directory())

ty := "uvx ty@1.5.0"
ruff := "uvx ruff@0.17.8"
pyrefly := "uvx pyrefly@1.5.3"
tox := "uvx --with tox-uv -- tox"
tombi := "uvx tombi@1.12.0"
tach := "uvx tach@0.35.3"
mypy := "uvx mypy@2.5.0"
pyclean := "uvx pyclean"
tuna := "uvx tuna"

[doc('List available commands.')]
help:
    @just --justfile {{ justfile() }} --list --list-submodules --unsorted

[private]
[script]
assert-in-project $project:
    cd -P -- "$PROJECT_ROOT/$project"
    [[ "$PWD" == "$PROJECT_ROOT" || "$PWD" == "$PROJECT_ROOT/"* ]] || {
        echo "Outside project root: $PWD" >&2
        exit 1
    }

[private]
[working-directory(project)]
demo project="." *args: (assert-in-project project)
    shift; echo "Passed args: '${*}'"

[doc('Install the project in editable mode.')]
[group("development")]
install:
    uv pip install --editable .

[doc('Clean the workspace, create a uv virtualenv, and install the project editable.')]
[group("development")]
setup:
    #!/usr/bin/env bash
    set -eu

    git clean -fdx
    uv venv
    . .venv/bin/activate
    uv pip install --editable .
    git submodule update --init --recursive

[doc("Synchronize the development environment for the selected project.")]
[group("development")]
[working-directory(project)]
sync project="." *args: (assert-in-project project)
    shift && uv sync "$@"

[doc("Lock the workspace at the root or lock a package directory independently.")]
[group("development")]
[script]
[working-directory(project)]
lock project="." *args: (assert-in-project project)
    set -v
    shift

    # Discover the selected project through a symlink outside the workspace.
    project_dir=$(pwd -P)
    lock_dir=$(mktemp -d -- "/tmp/${PROJECT_ROOT##*/}.lock.XXXXXX")
    lock_project="$lock_dir/${project_dir##*/}"
    ln -s -- "$project_dir" "$lock_project"
    uv lock --project "$lock_project" "$@"

[doc("Run linters and type checkers.")]
[group("quality")]
lint project=".": (ruff project) (ty project) (pyrefly project)

[doc("Run Ruff.")]
[group("quality")]
[working-directory(project)]
ruff project="." *args: (assert-in-project project)
    shift && {{ ruff }} check "$@"

[doc("Run tombi lint (toml linter).")]
[group("quality")]
[working-directory(project)]
tombi-lint project="." *args: (assert-in-project project)
    shift && {{ tombi }} lint "$@"

[doc("Run tach.")]
[group("quality")]
tach *args:
    {{ tach }} check "$@"

[doc("Run mypy.")]
[group("quality")]
[working-directory(project)]
mypy project="." *args: (assert-in-project project)
    shift && {{ mypy }} "$@"

[doc("Run ty.")]
[group("quality")]
[working-directory(project)]
ty project="." *args: (assert-in-project project)
    shift && {{ ty }} check "$@"

[doc("Run Pyrefly.")]
[group("quality")]
[working-directory(project)]
pyrefly project="." *args: (assert-in-project project)
    shift && {{ pyrefly }} check "$@"

[doc("Organize imports and format source code.")]
[group("quality")]
[working-directory(project)]
format project=".": (assert-in-project project)
    {{ ruff }} check --select I --fix
    {{ ruff }} format

[doc("Run tombi format (toml format).")]
[group("quality")]
[working-directory(project)]
tombi-format project="." *args: (assert-in-project project)
    shift && {{ tombi }} format "$@"

[doc("Run pytest in the selected project directory.")]
[group("test")]
[working-directory(project)]
test project="." *args: (assert-in-project project)
    shift && uv run pytest "$@"

[doc("Run pytest benchmarks. Pass . before pytest arguments to use the current project.")]
[group("test")]
[working-directory(project)]
bench project="." *args: (assert-in-project project)
    shift && exec uv run --with 'pytest-benchmark[histogram]' pytest \
        -p benchmark \
        -o 'testpaths=benches' \
        --benchmark-only \
        --benchmark-autosave \
        --benchmark-compare \
        --ignore="benches/third_party/test_cpp_kernel_fusion.py" \
        "$@"

[doc("Profile imtskit imports and open the trace in Tuna.")]
[group("test")]
profile-imports:
    uv run python -X importtime -c 'import numpy, torch, torchode; import imtskit' \
        2> tests/import_time.log
    {{ tuna }} tests/import_time.log

[doc("Run a project's tests and doctests with branch coverage and write .reports/coverage/index.html.")]
[group("test")]
[working-directory(project)]
coverage project="." *args: (assert-in-project project)
    mkdir -p .reports/coverage
    shift && COVERAGE_FILE=.reports/coverage/.coverage \
        uv run --with 'pytest-cov' pytest \
        -p pytest_cov \
        -o 'testpaths=src tests' \
        --doctest-modules \
        --ignore="tests/experiments" \
        --cov-branch \
        --cov="src" \
        --cov-report="term-missing" \
        --cov-report="html:.reports/coverage" \
        "$@"

[doc("Run tox.")]
[group("test")]
[working-directory(project)]
tox project="." *args: (assert-in-project project)
    shift && {{ tox }} "$@"

[doc("Build wheel and source distributions.")]
[group("build")]
[working-directory(project)]
build project="." *args: (assert-in-project project)
    shift && uv build "$@"

[doc('Build release source and wheel distributions.')]
[group("build")]
[working-directory(project)]
build-release project="." *args: (assert-in-project project)
    shift && uv build -Ccmake.build-type=Release "$@"

[doc('Build a debug wheel.')]
[group("build")]
[working-directory(project)]
build-debug project="." *args: (assert-in-project project)
    shift && uv build --wheel -Ccmake.build-type=Debug "$@"

clean_exclusions := "-path './third_party' -prune -o -name '.venv' -prune -o"

[doc("Remove generated artifacts and caches.")]
[group("build")]
[working-directory(project)]
clean project=".": (assert-in-project project)
    find . -maxdepth 1 -type d -name 'build' -exec rm -rf -- {} +  # scikit-build-core
    find . -maxdepth 1 -type d -name 'dist' -exec rm -rf -- {} +  # uv build
    find . {{ clean_exclusions }} -type d -name '__pycache__' -prune -exec rm -rf -- {} +
    find . {{ clean_exclusions }} -type d -name '.tox' -prune -exec rm -rf -- {} +  # tox
    find . {{ clean_exclusions }} -type d -name '.ruff_cache' -prune -exec rm -rf -- {} +  # ruff
    find . {{ clean_exclusions }} -type d -name '.pytest_cache' -prune -exec rm -rf -- {} +  # pytest
    find . {{ clean_exclusions }} -type d -name '.mypy_cache' -prune -exec rm -rf -- {} +  # mypy
    find . {{ clean_exclusions }} -type d -name '.pyright' -prune -exec rm -rf -- {} +  # pyright
    find . {{ clean_exclusions }} -type d -name '.benchmarks' -prune -exec rm -rf -- {} +  # pytest-benchmark
    find . {{ clean_exclusions }} -type d -name '.reports' -prune -exec rm -rf -- {} +  # coverage
    find . {{ clean_exclusions }} -type d -name '.ipynb_checkpoints' -prune -exec rm -rf -- {} +  # jupyter
    find . {{ clean_exclusions }} -type d -name '.cache' -prune -exec rm -rf -- {} +  # zensical
    find . {{ clean_exclusions }} -type d -name '.tach' -prune -exec rm -rf -- {} +  # tach

[confirm("Publish distributions to PyPI?")]
[doc("Publish distributions to PyPI.")]
[group("build")]
[working-directory(project)]
publish project="." *args: (assert-in-project project)
    shift && uv publish "$@"
