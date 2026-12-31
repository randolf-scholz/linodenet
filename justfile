#!/usr/bin/env just --justfile
set minimum-version := "1.59.0"
set shell := ["sh", "-cu"]
set script-interpreter := ["bash", "-euo", "pipefail"]
set positional-arguments

mod docs

PROJECT_DIR := canonicalize(justfile_directory())
SOURCE_DIR := "src"
TESTS_DIR := "tests"
BUILD_DIR := "build"

ty := "uvx ty@1.5.0"
ruff := "uvx ruff@0.17.8"
pyrefly := "uvx pyrefly@1.5.3"
tox := "uvx --with tox-uv -- tox"
tombi := "uvx tombi@1.12.0"
tach := "uvx tach@0.35.3"
mypy := "uvx mypy@2.5.0"
pyclean := "uvx pyclean"
clang-format := "uvx clang-format@23.1.8"
tuna := "uvx tuna"

export TOX_PARALLEL := env("TOX_PARALLEL", "auto")
export TOX_CPUS_PER_WORKER := env("TOX_CPUS_PER_WORKER", "1")

[doc('List available commands.')]
help:
    @just --justfile {{ justfile() }} --list --list-submodules --unsorted

[private]
[script]
assert-in-project $project:
    project_root={{ quote(PROJECT_DIR) }}
    cd -P -- "$project_root/$project"
    [[ "$PWD" == "$project_root" || "$PWD" == "$project_root/"* ]] || {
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
sync *args:
    uv sync "$@"

[doc("Lock the workspace at the root or lock a package directory independently.")]
[group("development")]
[script]
lock *args:
    # Discover the selected project through a symlink outside the workspace.
    set -v
    project_dir=$(pwd -P)
    lock_dir=$(mktemp -d -- {{ quote("/tmp/" + file_name(PROJECT_DIR) + ".lock.XXXXXX") }})
    lock_project="$lock_dir/${project_dir##*/}"
    ln -s -- "$project_dir" "$lock_project"
    uv lock --project "$lock_project" "$@"

[doc("Run linters and type checkers.")]
[group("quality")]
lint *args: (ruff args) (ty args) (pyrefly args)

[doc("Run Ruff.")]
[group("quality")]
ruff *args:
    {{ ruff }} check "$@"

[doc("Run tombi lint (toml linter).")]
[group("quality")]
tombi-lint *args:
    {{ tombi }} lint "$@"

[doc("Run tach.")]
[group("quality")]
tach *args:
    {{ tach }} check "$@"

[doc("Run mypy.")]
[group("quality")]
mypy *args:
    {{ mypy }} "$@"

[doc("Run clang-tidy on the C++ extension. Accepts run-clang-tidy options and file regexes.")]
[group("quality")]
clang-tidy *args:
    uv run --no-sync cmake \
        -S {{ quote(SOURCE_DIR / "imtskit_special") }} \
        -B {{ quote(BUILD_DIR / "clang-tidy") }} \
        -G Ninja \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    # run-clang-tidy pipes the output of clang-tidy, which disables its terminal detection.
    if [ -t 1 ]; then set -- -use-color=true "$@"; fi; \
        uv run --no-sync run-clang-tidy.py -quiet -p {{ quote(BUILD_DIR / "clang-tidy") }} "$@"

[doc("Run ty.")]
[group("quality")]
ty *args:
    {{ ty }} check "$@"

[doc("Run Pyrefly.")]
[group("quality")]
pyrefly *args:
    {{ pyrefly }} check "$@"

[doc("Organize imports and format source code.")]
[group("quality")]
format:
    {{ ruff }} check --select I --fix
    {{ ruff }} format

[doc("Format the C++ extension. Pass --dry-run -Werror to only check the formatting.")]
[group("quality")]
clang-format *args:
    find {{ quote(SOURCE_DIR / "imtskit_special" / "csrc") }} -type f \( -name '*.cpp' -o -name '*.h' \) \
        -exec {{ clang-format }} -i "$@" {} +

[doc("Run tombi format (toml format).")]
[group("quality")]
tombi-format *args:
    {{ tombi }} format "$@"

[doc("Run pytest in the selected project directory.")]
[group("test")]
test *args:
    uv run pytest "$@"

[doc("Run pytest benchmarks. Pass . before pytest arguments to use the current project.")]
[group("test")]
bench *args:
    uv run --with 'pytest-benchmark[histogram]' pytest \
        -p benchmark \
        -o 'testpaths=benches' \
        --benchmark-json=benches/benchmarks.local.json \
        --benchmark-only \
        --benchmark-autosave \
        --benchmark-sort=mean \
        --benchmark-group-by=group,func \
        --benchmark-time-unit=ms \
        --ignore="benches/third_party/test_cpp_kernel_fusion.py" \
        "$@"

[doc("Profile imtskit imports and open the trace in Tuna.")]
[group("test")]
profile-imports:
    uv run python -X importtime -c 'import numpy, torch, torchode; import imtskit' \
        2> {{ quote(TESTS_DIR / "import_time.log") }}
    {{ tuna }} {{ quote(TESTS_DIR / "import_time.log") }}

# Pytest splits testpaths into arguments and expands each as a glob.
coverage_testpaths := replace_regex(quote(SOURCE_DIR) + " " + quote(TESTS_DIR), '[*?\[]', '[$0]')

[doc("Run a project's tests and doctests with branch coverage and write .reports/coverage/index.html.")]
[group("test")]
coverage *args:
    mkdir -p .reports/coverage
    COVERAGE_FILE=.reports/coverage/.coverage \
        uv run --with 'pytest-cov' pytest \
        -p pytest_cov \
        -o {{ quote("testpaths=" + coverage_testpaths) }} \
        --doctest-modules \
        --ignore={{ quote(TESTS_DIR / "experiments") }} \
        --cov-branch \
        --cov={{ quote(SOURCE_DIR) }} \
        --cov-report="term-missing" \
        --cov-report="html:.reports/coverage" \
        "$@"

[doc("Run tox in the current directory, or in the directory given as first argument.")]
[group("test")]
[no-cd]
tox *args:
    if [ -d "${1:-}" ]; then cd -- "$1"; shift; fi; {{ tox }} "$@"

[doc("Build wheel and source distributions.")]
[group("build")]
build *args:
    uv build "$@"

[doc('Build release source and wheel distributions.')]
[group("build")]
build-release *args:
    uv build -Ccmake.build-type=Release "$@"

[doc('Build a debug wheel.')]
[group("build")]
build-debug *args:
    uv build --wheel -Ccmake.build-type=Debug "$@"

clean_exclusions := "-path './third_party' -prune -o -name '.venv' -prune -o"

[doc("Remove generated artifacts and caches.")]
[group("build")]
clean:
    find . -maxdepth 1 -type d -name {{ quote(replace_regex(BUILD_DIR, '[*?\[\\]', '\$0')) }} \
        -exec rm -rf -- {} +  # scikit-build-core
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
publish *args:
    uv publish "$@"
