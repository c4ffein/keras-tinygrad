#!/usr/bin/env bash
# The referee: Keras' OWN test suite run against this package.
#
# No sibling checkout, nothing edited by hand. This script
#   1. clones keras-team/keras at the tag matching the installed pin into
#      .referee/keras-v<ver> (shallow; reused on later runs),
#   2. builds .referee/venv-<ver> (python 3.12 — tensorflow-cpu + grain are
#      needed merely to COLLECT the preprocessing tests; jax for a few
#      numerics comparisons) with this package installed editable,
#   3. runs pytest from INSIDE the keras tree with this package imported
#      first (`-p keras_tinygrad`), exactly as an end user's keras gets it:
#      on a 3.15.x tag the tree's stock sources get the six dispatch
#      patches at import, on a >= 3.16 tag keras loads the backend by name,
#   4. compares the FAILED set against the tag's baseline,
#      scripts/referee-baseline-<major.minor>.txt — any difference (new
#      failure OR newly-green test) exits 1, so a baseline is only ever
#      moved deliberately, with a real tally.
#
#   scripts/referee.sh                       # full tree of record: keras/src/layers
#   scripts/referee.sh keras/src/ops/nn_test.py   # any paths: known failures stay green, any other is red
#   KERAS_VERSION=3.16.0 scripts/referee.sh  # another keras tag (default: the one .venv holds)
#   PYTEST_ARGS="-x -k dense" scripts/referee.sh  # a subset run, judged like custom paths
#
# Guard rails (2026-09-21: a runaway lazy graph in one linalg test pinned the
# whole box — load average 174 — until the process was killed from the
# host). The run is niced, its address space is capped (REFEREE_MEM_MB,
# default 10240; 0 disables — measured 2026-12-14 over the whole layers
# tree: keras 3.15.1 peaks at 5.3 GB of address space / 2.5 GB RSS, keras
# 3.16.0 at 8.2 GB / 6.0 GB; at the old default of 8192 the 3.16 tree hit
# the cap near test 1,750 and every later test failed with MemoryError),
# and every test has a wall-clock budget (REFEREE_TEST_TIMEOUT seconds,
# default 900; 0 disables) — so a runaway is ONE red test with a traceback,
# and the rest of the tree still runs. The cap is per process: run ONE
# referee at a time on a shared box (two trees in parallel took this one
# down again on 2026-12-14).
#
# One kind of runaway escapes both rails: a lazy graph tinygrad cannot
# schedule in bounded time or memory. pytest-timeout never gets a word in
# (the interpreter is inside one C-level call), and once the cap is hit the
# process keeps the memory and takes every later test down with
# MemoryError. A test known to do that is marked `!` in the baseline. It is
# NOT skipped: it is left out of the shared process and run after it in a
# process of its own, under a hard kill at REFEREE_TEST_TIMEOUT and a
# tighter address-space cap (REFEREE_ISOLATED_MEM_MB, default 6144) — a
# killed test is a FAILED line like any other, and one that starts passing
# is reported as NOW PASSING like any other.
#
# Runtime: the layers tree is ~25 min single-process. CI runs it weekly and
# on demand (.github/workflows/referee.yml); locally, `make referee`.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
REFEREE_DIR=${REFEREE_DIR:-$REPO/.referee}
REFEREE_PYTHON=${REFEREE_PYTHON:-3.12}
DEFAULT_PATHS=(keras/src/layers)

KERAS_VERSION=${KERAS_VERSION:-$(uv run --project "$REPO" python -c \
  'import importlib.metadata as m; print(m.version("keras"))')}
# The DEPENDENCY string, i.e. one with a version operator: the bare
# `"tinygrad"` in pyproject's keywords comes first in the file, and until
# 2026-09-21 that is what this matched — the venv got the latest tinygrad
# (0.14.0), not the pin.
TINYGRAD_PIN=$(grep -oE '"tinygrad[<>=!~][^"]*"' "$REPO/pyproject.toml" | head -1 | tr -d '"')
[ -n "$TINYGRAD_PIN" ] || { echo "referee: no tinygrad version pin found in pyproject.toml"; exit 2; }
TREE=$REFEREE_DIR/keras-v$KERAS_VERSION
VENV=$REFEREE_DIR/venv-$KERAS_VERSION
# One baseline per keras minor: the known-failed set belongs to the tag's
# tests as much as to the backend (3.16 reworked the float8 tests that 3.15
# cannot pass). A minor without a file is judged against an empty baseline:
# every failure is reported as new.
BASELINE=$REPO/scripts/referee-baseline-${KERAS_VERSION%.*}.txt
if [ ! -f "$BASELINE" ]; then
  echo "referee: no baseline file for keras ${KERAS_VERSION%.*} ($BASELINE): judging against an empty one"
  BASELINE=/dev/null
fi

# tinygrad's CPU jit shells out to clang; scripts/zigcc stands in where
# there is none (zig cc from the ziglang wheel, installed into .zig/).
if ! command -v clang >/dev/null 2>&1; then
  "$REPO/scripts/zigcc" --install
  export CC=$REPO/scripts/zigcc
fi

if [ ! -d "$TREE" ]; then
  echo "referee: cloning keras v$KERAS_VERSION -> $TREE"
  git -c advice.detachedHead=false clone --quiet --depth 1 --branch "v$KERAS_VERSION" \
    https://github.com/keras-team/keras.git "$TREE"
fi
if [ ! -x "$VENV/bin/python" ]; then
  echo "referee: building $VENV (python $REFEREE_PYTHON)"
  uv venv --quiet --python "$REFEREE_PYTHON" "$VENV"
  uv pip install --quiet --python "$VENV/bin/python" \
    "keras==$KERAS_VERSION" "$TINYGRAD_PIN" pytest numpy scipy pillow pandas \
    tensorflow-cpu grain "jax[cpu]" pytest-timeout
  uv pip install --quiet --python "$VENV/bin/python" --no-deps -e "$REPO"
fi
# torch, CPU build: keras >= 3.16's ops/nn_test.py imports keras' torch
# backend at module top, so without it the file is a collection error; on
# 3.15 twelve of its tests fail on the same import. Checked on every run
# because a venv built before this line existed has none.
if ! "$VENV/bin/python" -c "import importlib.util as u, sys; sys.exit(u.find_spec('torch') is None)" 2>/dev/null; then
  echo "referee: installing torch (CPU) into $VENV"
  uv pip install --quiet --python "$VENV/bin/python" torch \
    --index-url https://download.pytorch.org/whl/cpu
fi

# Cheap and idempotent: an existing venv may hold a tinygrad outside the pin
# (see TINYGRAD_PIN above).
uv pip install --quiet --python "$VENV/bin/python" "$TINYGRAD_PIN"
# A venv built before the guard rails existed has no pytest-timeout.
if ! "$VENV/bin/python" -c "import pytest_timeout" 2>/dev/null; then
  uv pip install --quiet --python "$VENV/bin/python" pytest-timeout
fi

REFEREE_MEM_MB=${REFEREE_MEM_MB:-10240}
REFEREE_ISOLATED_MEM_MB=${REFEREE_ISOLATED_MEM_MB:-6144}
REFEREE_TEST_TIMEOUT=${REFEREE_TEST_TIMEOUT:-900}
[ "$REFEREE_MEM_MB" -gt 0 ] && ulimit -v $((REFEREE_MEM_MB * 1024))
ulimit -c 0  # no core files (see the shutdown-abort note below: ~1 GB each)

cd "$TREE"
# Preflight: the TREE's keras must win over the venv's installed wheel
# (cwd is sys.path[0] under `python -m pytest`), and the backend must load
# (through the hook on 3.15.x, by name on >= 3.16).
KERAS_BACKEND=tinygrad "$VENV/bin/python" - <<'PY'
import keras_tinygrad, keras, os
assert keras.__file__.startswith(os.getcwd()), f"wrong keras: {keras.__file__}"
print(f"referee: keras {keras.__version__} from {keras.__file__}")
print(f"referee: backend {keras.backend.backend()}")
import importlib.metadata as m
print(f"referee: tinygrad {m.version('tinygrad')}")
PY

PATHS=("$@"); [ ${#PATHS[@]} -eq 0 ] && PATHS=("${DEFAULT_PATHS[@]}")
# Trailing slashes would make the tree of record look like a custom path.
PATHS=("${PATHS[@]%/}")
LOG=$REFEREE_DIR/last-run.log

# The baseline's `!` entries that fall under this run's paths (see the
# guard-rail note at the top): deselected from the shared process, run one
# by one after it.
ISOLATED=(); DESELECT=()
while IFS= read -r t; do
  for p in "${PATHS[@]}"; do
    case "$t" in "$p"*) ISOLATED+=("$t"); DESELECT+=(--deselect "$t"); break ;; esac
  done
done < <(sed -n 's/^![[:space:]]*//p' "$BASELINE")

set +e
# shellcheck disable=SC2086
KERAS_BACKEND=tinygrad nice -n 10 "$VENV/bin/python" -m pytest -p keras_tinygrad \
  "${PATHS[@]}" -q --no-header -p no:cacheprovider --timeout="$REFEREE_TEST_TIMEOUT" \
  "${DESELECT[@]}" ${PYTEST_ARGS:-} 2>&1 | tee "$LOG" \
  | grep -E "^FAILED |^ERROR |^=+ .*(passed|failed|error)" | tail -12
PYTEST_STATUS=${PIPESTATUS[0]}

ISOLATED_NOTE=""; ILOG=$REFEREE_DIR/last-run.isolated.log; : > "$ILOG"
: > "$REFEREE_DIR/isolated-failed.txt"
if [ "$REFEREE_TEST_TIMEOUT" -gt 0 ]; then KILL=(timeout -k 10 "$REFEREE_TEST_TIMEOUT"); else KILL=(); fi
for t in "${ISOLATED[@]}"; do
  echo "referee: own process, ${REFEREE_TEST_TIMEOUT}s hard limit, ${REFEREE_ISOLATED_MEM_MB} MB: $t"
  (
    [ "$REFEREE_ISOLATED_MEM_MB" -gt 0 ] && ulimit -v $((REFEREE_ISOLATED_MEM_MB * 1024))
    KERAS_BACKEND=tinygrad nice -n 10 "${KILL[@]}" "$VENV/bin/python" -m pytest -p keras_tinygrad \
      "$t" -q --no-header -p no:cacheprovider
  ) >> "$ILOG" 2>&1
  ISTATUS=$?
  if [ "$ISTATUS" -eq 0 ]; then
    ISOLATED_NOTE+="passed "
  else
    # 1 is a pytest verdict, 124 / 137 the hard limit's kill, anything else
    # a crash: all of them FAILED.
    echo "$t" >> "$REFEREE_DIR/isolated-failed.txt"
    echo "FAILED $t - own process, exit $ISTATUS"
    ISOLATED_NOTE+="failed(exit $ISTATUS) "
  fi
done
set -e

# Guarded greps: a fully GREEN run has zero FAILED lines and grep exits 1 —
# under `set -euo pipefail` the unguarded version killed the script at the
# exact moment everything passed.
TALLY=$(grep -E "^=+ .*(passed|failed|error)" "$LOG" | tail -1 || true)
echo
echo "referee: keras v$KERAS_VERSION  ${PATHS[*]}"
echo "referee: ${TALLY:-NO PYTEST SUMMARY LINE — crash? see $LOG}"
[ ${#ISOLATED[@]} -gt 0 ] && echo "referee: + ${#ISOLATED[@]} in a process of their own, not counted in the line above: ${ISOLATED_NOTE}(log: $ILOG)"

# A test file that imports tensorflow (ops/image_test, the preprocessing
# tree) made the interpreter abort AT EXIT with tinygrad 0.13 in the same
# process — `free(): invalid pointer`, exit 134, after pytest has printed
# its complete summary; same on the unmodified tree, no test affected
# (2026-09-21). Not seen on 0.14, the pin since that day; kept because it
# costs nothing and a future tinygrad may bring it back. Only THAT shape is
# tolerated, loudly: any abort without a
# final summary line is still a crash.
if [ "$PYTEST_STATUS" -ge 2 ]; then
  if [ "$PYTEST_STATUS" -eq 134 ] && [ -n "$TALLY" ] && tail -3 "$LOG" | grep -q "free(): invalid pointer"; then
    echo "referee: WARNING — interpreter aborted at exit (134, free(): invalid pointer) AFTER the complete summary; judging the run by its results"
  else
    echo "referee: pytest crashed/aborted (exit $PYTEST_STATUS) — see $LOG"; exit "$PYTEST_STATUS"
  fi
fi
if grep -qE "^ERROR " "$LOG"; then
  echo "referee: COLLECTION/SETUP ERRORS — see $LOG"; exit 1
fi

{ { grep -E "^FAILED " "$LOG" || true; } | sed 's/^FAILED //; s/ - .*//'; cat "$REFEREE_DIR/isolated-failed.txt"; } | sort -u > "$REFEREE_DIR/failed.txt"
grep -vE '^[[:space:]]*(#|$)' "$BASELINE" | sed 's/^![[:space:]]*//' | sort -u > "$REFEREE_DIR/baseline.txt"
NEW=$(comm -23 "$REFEREE_DIR/failed.txt" "$REFEREE_DIR/baseline.txt")

# A run that cannot have executed the whole tree of record — custom paths
# (referee-quick, a dispatch paths input) or any extra pytest args (`-k`,
# `-x` deselect/stop early) — must not report the unexecuted baseline
# entries as NOW PASSING.
if [ "${PATHS[*]}" != "${DEFAULT_PATHS[*]}" ] || [ -n "${PYTEST_ARGS:-}" ]; then
  # Custom paths (referee-quick, dispatch with a paths input) are judged
  # against the baseline too: known failures inside the subset stay green,
  # ANY other failure is red. Raw pytest status cannot be used here —
  # dense_test's known float8 failure would make referee-quick permanently
  # red — and the old unconditional `exit 0` made it permanently green.
  if [ -n "$NEW" ]; then
    echo "referee: NEW FAILURES (not in baseline):"; echo "$NEW" | sed 's/^/  /'; exit 1
  fi
  echo "referee: OK — failures (if any) are baseline-known; the full-baseline check needs the tree of record"
  exit 0
fi

FIXED=$(comm -13 "$REFEREE_DIR/failed.txt" "$REFEREE_DIR/baseline.txt")
if [ -z "$NEW" ] && [ -z "$FIXED" ]; then
  echo "referee: OK — failed set == baseline ($(wc -l < "$REFEREE_DIR/baseline.txt") known, $(basename "$BASELINE"))"; exit 0
fi
[ -n "$NEW" ]   && { echo "referee: NEW FAILURES (regression):"; echo "$NEW" | sed 's/^/  /'; }
[ -n "$FIXED" ] && { echo "referee: NOW PASSING (move the baseline, with this tally as the receipt):"; echo "$FIXED" | sed 's/^/  /'; }
exit 1
