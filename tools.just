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

[doc("Synchronize the development environment for the selected project.")]
[group("development")]
[working-directory(project)]
sync project="." *args:
    shift && uv sync "$@"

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

[doc("Upgrade the workspace lockfile and sync the selected project.")]
[group("development")]
[working-directory(project)]
upgrade project=".":
    uv lock --upgrade
    uv sync

[doc('Run pyclean.')]
[group("development")]
pyclean project=".":
    {{ pyclean }} {{ quote(project) }} --debris

clean_exclusions := "-path './third_party' -prune -o -name '.venv' -prune -o"

[doc("Remove generated artifacts and caches.")]
[group("development")]
[working-directory(project)]
clean project=".":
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
[working-directory(project)]
ruff project="." *args:
    shift && {{ ruff }} check "$@"

[doc("Run tombi lint (toml linter).")]
[group("lint")]
[working-directory(project)]
tombi-lint project="." *args:
    shift && {{ tombi }} lint "$@"

[doc("Run tach.")]
[group("lint")]
tach *args:
    {{ tach }} check "$@"

[doc("Run mypy.")]
[group("typing")]
[working-directory(project)]
mypy project="." *args:
    shift && {{ mypy }} "$@"

[doc("Run ty.")]
[group("typing")]
[working-directory(project)]
ty project="." *args:
    shift && {{ ty }} check "$@"

[doc("Run Pyrefly.")]
[group("typing")]
[working-directory(project)]
pyrefly project="." *args:
    shift && {{ pyrefly }} check "$@"

[doc("Organize imports and format source code.")]
[group("formatting")]
[working-directory(project)]
format project=".":
    {{ ruff }} check --select I --fix
    {{ ruff }} format

[doc("Run tombi format (toml format).")]
[group("formatting")]
[working-directory(project)]
tombi-format project="." *args:
    shift && {{ tombi }} format "$@"

[doc("Run pytest in the selected project directory.")]
[group("test")]
[working-directory(project)]
pytest project="." *args:
    shift && uv run pytest "$@"

[doc("Run pytest benchmarks from the selected project's benches/ by default.")]
[group("test")]
[working-directory(project)]
bench project="." *args:
    shift && uv run --with 'pytest-benchmark[histogram]' pytest \
        -p benchmark \
        -o 'testpaths=benches' \
        --benchmark-only \
        --benchmark-autosave \
        --benchmark-compare \
        --ignore="benches/third_party/test_cpp_kernel_fusion.py" \
        "$@"

[doc("Run a project's tests and doctests with branch coverage and write .reports/coverage/index.html.")]
[group("test")]
[working-directory(project)]
coverage project="." *args:
    mkdir -p .reports/coverage
    shift && \
        COVERAGE_FILE=.reports/coverage/.coverage \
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
tox project="." *args:
    shift && {{ tox }} "$@"

[doc("Build documentation.")]
[group("distribution")]
zensical *args:
    {{ zensical }} build --strict --config-file docs/zensical.toml "$@"

[doc("Build wheel and source distributions.")]
[group("distribution")]
[working-directory(project)]
build project="." *args:
    shift && uv build "$@"

[confirm("Publish distributions to PyPI?")]
[doc("Publish distributions to PyPI.")]
[group("distribution")]
[working-directory(project)]
publish project="." *args:
    shift && uv publish "$@"

[doc("Display the project license.")]
[group("information")]
[working-directory(project)]
license project=".":
    @cat LICENSE

[doc("Display the project README.")]
[group("information")]
[working-directory(project)]
readme project=".":
    @cat README.md

[doc("Run linters and type checkers.")]
[group("meta")]
lint project=".": (ruff project) (ty project) (pyrefly project)

[doc("Run tests.")]
[group("meta")]
test project=".": (pytest project)
