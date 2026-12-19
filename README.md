# Scratch

A workspace for experiments, prototypes, benchmarks, and development notebooks.

This directory is a Git worktree attached to the orphan branch `scratch`.
Its history is independent of `main` and `develop`, and its contents are
excluded from the main project's development tools via `.gitignore`.

All commands below are run from the project root.

## Initial setup

Add `/.scratch/` to the project's `.gitignore`, then create the worktree:

```bash
git worktree add --orphan -b scratch .scratch
```

Create a separate `.gitignore` and README inside `.scratch/`,
then commit and push:

```bash
git -C .scratch add .
git -C .scratch commit -m "Initialize scratch workspace"
git -C .scratch push -u origin scratch
```

## Setup on another machine

```bash
git fetch origin
git worktree add --track -b scratch .scratch origin/scratch
```

## Synchronization

```bash
# Pull changes
git -C .scratch pull --ff-only

# Commit and push changes
git -C .scratch add .
git -C .scratch commit -m "Update scratch workspace"
git -C .scratch push
```

## Removal

Remove the local worktree while retaining the branch and its history:

```bash
git worktree remove .scratch
```

Restore it later:

```bash
git worktree add .scratch scratch
```

## Notes

- Requires Git 2.42 or later for initial orphan worktree creation.
- The scratch workspace has its own `.gitignore`.
- Git hooks and remotes are shared between worktrees.
- Never merge `scratch` into the project's regular branches.
