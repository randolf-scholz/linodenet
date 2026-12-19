set minimum-version := "1.59.0"
set positional-arguments
set shell := ["sh", "-cu"]

ty := "uvx ty@1.5.0"
ruff := "uvx ruff@0.17.8"
pyrefly := "uvx pyrefly@1.5.3"
tox := "uvx --with tox-uv -- tox"
tombi := "uvx tombi@1.12.0"
tach := "uvx tach@0.35.3"
mypy := "uvx mypy@2.5.0"
pyclean := "uvx pyclean"
zensical := "uvx --with 'mkdocstrings[python]' -- zensical"

export TOX_PARALLEL := env("TOX_PARALLEL", "auto")
export TOX_CPUS_PER_WORKER := env("TOX_CPUS_PER_WORKER", "2")

[doc("List available recipes.")]
help:
    @just --list

[doc("Synchronize the development environment.")]
[group("development")]
sync *args:
    uv sync "$@"

[doc("Lock the workspace at the root or lock a package directory independently.")]
[group("development")]
lock project="." *args:
    #!/usr/bin/env bash
    set -eu

    caller_dir=$PWD
    project=$1
    shift
    cd -- "$project"

    # Discover the selected project through a symlink outside the workspace.
    lock_dir=$(mktemp -d -- "/tmp/${caller_dir##*/}.lock.XXXXXX")
    lock_project="$lock_dir/${PWD##*/}"
    ln -s -- "$PWD" "$lock_project"
    uv lock --project "$lock_project" "$@"

[doc("Upgrade project dependencies.")]
[group("development")]
upgrade:
    uv lock --upgrade
    uv sync

[doc('Run pyclean.')]
[group("development")]
pyclean directory=".":
    {{ pyclean }} {{ quote(directory) }} --debris

clean_exclusions := "-path './third_party' -prune -o -name '.venv' -prune -o"

[doc("Remove generated artifacts and caches.")]
[group("development")]
clean:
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

[doc("Run Ruff.")]
[group("lint")]
ruff *args:
    {{ ruff }} check "$@"

[doc("Run tombi lint (toml linter).")]
[group("lint")]
tombi-lint *args:
    {{ tombi }} lint "$@"

[doc("Run tach.")]
[group("lint")]
tach *args:
    {{ tach }} check "$@"

[doc("Run mypy.")]
[group("typing")]
mypy *args:
    {{ mypy }} "$@"

[doc("Run ty.")]
[group("typing")]
ty *args:
    {{ ty }} check "$@"

[doc("Run Pyrefly.")]
[group("typing")]
pyrefly *args:
    {{ pyrefly }} check "$@"

[doc("Organize imports and format source code.")]
[group("formatting")]
format:
    {{ ruff }} check --select I --fix
    {{ ruff }} format

[doc("Run tombi format (toml format).")]
[group("formatting")]
tombi-format *args:
    {{ tombi }} format "$@"

[doc("Run pytest in the selected project directory.")]
[group("test")]
pytest project="." *args:
    #!/usr/bin/env bash
    set -eu

    cd -- "$1"
    shift
    uv run pytest "$@"

[doc("Run pytest benchmarks from the current project's benches/ by default.")]
[group("test")]
bench *args:
    uv run --with 'pytest-benchmark[histogram]' pytest \
        -p benchmark \
        -o 'testpaths=benches' \
        --benchmark-only \
        --benchmark-autosave \
        --benchmark-compare \
        --ignore="benches/third_party/test_cpp_kernel_fusion.py" \
        "$@"

[doc("Run a project's tests and doctests with branch coverage and write .reports/coverage/index.html.")]
[group("test")]
coverage project="." *args:
    #!/usr/bin/env bash
    set -eu

    cd -- "$1"
    shift
    mkdir -p .reports/coverage

    export COVERAGE_FILE=.reports/coverage/.coverage
    uv run --with 'pytest-cov' pytest \
        -p pytest_cov \
        -o 'testpaths=src tests' \
        --doctest-modules
        --ignore="tests/experiments" \
        --cov-branch \
        --cov="src" \
        --cov-report="term-missing" \
        --cov-report="html:.reports/coverage" \
        "$@"

[doc("Run tox.")]
[group("test")]
tox *args:
    {{ tox }} "$@"

[doc("Build documentation.")]
[group("distribution")]
zensical *args:
    {{ zensical }} build --strict --config-file docs/zensical.toml "$@"

[doc("Build wheel and source distributions.")]
[group("distribution")]
build *args:
    uv build "$@"

[confirm("Publish distributions to PyPI?")]
[doc("Publish distributions to PyPI.")]
[group("distribution")]
publish *args:
    uv publish "$@"

[doc("Display the project license.")]
[group("information")]
license:
    @cat LICENSE

[doc("Display the project README.")]
[group("information")]
readme:
    @cat README.md

[doc("Run linters and type checkers.")]
[group("meta")]
lint: ruff ty pyrefly

[doc("Run tests.")]
[group("meta")]
test: pytest
