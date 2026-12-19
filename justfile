#!/usr/bin/env just --justfile
set allow-duplicate-recipes # Keep the root help, clean, and build recipes.

import 'tools.just'

mod docs
mod benches

[doc('List available commands.')]
help:
    @just --justfile {{ justfile() }} --list --list-submodules --unsorted

[doc('Build release source and wheel distributions.')]
build-release:
    uv build -Ccmake.build-type=Release

[doc('Build a debug wheel.')]
build-debug:
    uv build --wheel -Ccmake.build-type=Debug

[doc('Build release source and wheel distributions.')]
build: build-release

[doc('Install the project in editable mode.')]
install:
    uv pip install --editable .

[doc('Clean the workspace, create a uv virtualenv, and install the project editable.')]
setup:
    #!/usr/bin/env bash
    set -eu

    git clean -fdx
    uv venv
    . .venv/bin/activate
    uv pip install --editable .
    git submodule update --init --recursive
