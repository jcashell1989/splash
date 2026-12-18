#!/usr/bin/env bash
# Sync jcashell1989/splash with upstream incoai/splash on macmini, test, and optionally package.
#
# Usage:
#   .github/scripts/fork-sync.sh status   # Fetch and show WorkMac update verdict (read-only)
#   .github/scripts/fork-sync.sh sync     # Fast-forward main, merge into custom, run checks
#   .github/scripts/fork-sync.sh build    # Run sync, then build portable tarball and DMG

set -euo pipefail

MODE="${1:-status}"
if [[ "$MODE" != "status" && "$MODE" != "sync" && "$MODE" != "build" ]]; then
  echo "Usage: $0 [status|sync|build]" >&2
  exit 2
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

if ! git remote get-url upstream >/dev/null 2>&1; then
  echo "Missing 'upstream' remote. Add it with: git remote add upstream https://github.com/incoai/splash.git" >&2
  exit 1
fi

echo "==> Fetching upstream and origin..."
git fetch upstream main --tags
git fetch origin --prune

echo "==> Analyzing upstream/main against custom..."
python3 .github/scripts/upstream_sync.py \
  --repo "$REPO_ROOT" \
  --custom-ref origin/custom \
  --upstream-ref upstream/main

if [[ "$MODE" == "status" ]]; then
  exit 0
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Working tree is dirty. Commit or stash changes before running '$MODE'." >&2
  exit 1
fi

echo "==> Fast-forwarding local and origin main to upstream/main..."
git branch -f main upstream/main
git push origin main:main
git push origin --tags

echo "==> Updating custom and merging upstream/main..."
git checkout custom
git pull --ff-only origin custom

AHEAD="$(git rev-list --count custom..upstream/main)"
if [[ "$AHEAD" -eq 0 ]]; then
  echo "custom is already up to date with upstream/main."
else
  if ! git merge --no-edit upstream/main; then
    echo ""
    echo "Merge conflicts detected. Resolve them, run 'git commit', then verify with:"
    echo "  make check-source && make check-native-cpu && make check-native-metal"
    echo "  make package && make dmg"
    exit 1
  fi
fi

echo "==> Running source, CPU, and Metal checks..."
NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"
make -j"$NCPU" check-source check-native-build
make check-native-cpu
make check-native-metal

if [[ "$MODE" == "build" ]]; then
  echo "==> Building portable tarball and desktop DMG..."
  make package
  make dmg
  echo ""
  echo "==> Artifacts ready in $REPO_ROOT/dist/:"
  ls -lh "$REPO_ROOT/dist/"
  echo ""
  echo "Next: push custom ('git push origin custom') to close any open sync PR, then copy dist/Splash-*.dmg to WorkMac."
else
  echo ""
  echo "Sync and checks passed. Push with: git push origin custom"
fi
