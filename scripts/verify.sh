#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> [1/8] Zero-hosted-CI guard"
if [ -d ".github/workflows" ]; then
    if grep -rnE "ubuntu-latest|macos-latest|windows-latest" .github/workflows >/dev/null 2>&1; then
        echo "FAIL: billable GitHub-hosted runner found in .github/workflows"
        exit 1
    fi
fi
echo "PASS: zero billable hosted CI workflows"

echo "==> [2/8] Zero-dependency, #![forbid(unsafe_code)], and zero unwrap/expect guard"
if ! grep -q '^#!\[forbid(unsafe_code)\]' crates/melitzcge-core/src/lib.rs; then
    echo "FAIL: missing #![forbid(unsafe_code)] in melitzcge-core"
    exit 1
fi
CORE_DEPS="$(awk '/^\[dependencies\]/{flag=1;next}/^\[/{flag=0}flag && NF && !/^#/' crates/melitzcge-core/Cargo.toml)"
if [ -n "$CORE_DEPS" ]; then
    echo "FAIL: melitzcge-core must have empty [dependencies], found: $CORE_DEPS"
    exit 1
fi
if grep -rnE '\.(unwrap|expect)\(' crates/melitzcge-core/src/ >/dev/null 2>&1; then
    echo "FAIL: .unwrap() or .expect() found in melitzcge-core library source"
    grep -rnE '\.(unwrap|expect)\(' crates/melitzcge-core/src/
    exit 1
fi
echo "PASS: core crate has 0 external deps, #![forbid(unsafe_code)], and 0 unwrap/expect"

echo "==> [3/8] Formatting check (cargo fmt --check)"
cargo fmt --check
echo "PASS: rustfmt clean"

echo "==> [4/8] Static lint (cargo clippy --all-targets -- -D warnings)"
cargo clippy --all-targets -- -D warnings
echo "PASS: clippy clean"

echo "==> [5/8] Release build & full test suite (cargo test --release)"
cargo test --release
cargo build --release
echo "PASS: all Rust tests passed"

echo "==> [6/8] CLI end-to-end smoke checks (static, dynamic, MCP, HAR round-trip)"
TMP_HAR="$(mktemp /tmp/melitzcge_verify_XXXXXX.har)"
TMP_SL4="$(mktemp /tmp/melitzcge_verify_XXXXXX.sl4)"
trap 'rm -f "$TMP_HAR" "$TMP_SL4" benchmarks/bench_c' EXIT

./target/release/melitzcge mcp-demo --json >/dev/null
./target/release/melitzcge solve-static --preset gtap3x3 --tariff-scale 0.5 --cbam-eu 80 --sl4-out "$TMP_SL4" --json >/dev/null
./target/release/melitzcge solve-dynamic --preset gtap3x3 --periods 5 --tariff-scale 0.0 --json >/dev/null
./target/release/melitzcge har-export --preset gtap3x3 --out "$TMP_HAR" >/dev/null
./target/release/melitzcge har-inspect --path "$TMP_HAR" >/dev/null
echo "PASS: CLI end-to-end checks passed"

echo "==> [7/8] Python/SciPy numerical parity & symmetric C99 (-O3) benchmark"
PY_BIN=""
for cand in "${PYTHON_BIN:-}" ".venv/bin/python" "$(command -v python3 || true)" "$HOME"/*/.venv/bin/python; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
        if "$cand" -c "import numpy, scipy" >/dev/null 2>&1; then
            PY_BIN="$cand"
            break
        fi
    fi
done

if [ -n "$PY_BIN" ]; then
    echo "Using Python with NumPy/SciPy: $PY_BIN"
    "$PY_BIN" benchmarks/bench_parity.py --check-only >/dev/null
    echo "PASS: live Python/SciPy parity and C/Rust benchmarks verified against benchmarks/results.json"
else
    echo "FAIL: no Python interpreter with numpy+scipy available to verify parity"
    exit 1
fi

echo "==> [8/8] Secret and local-path leak scan"
SCAN_FILES=(Cargo.toml README.md LICENSE docs/ scripts/ crates/ benchmarks/bench_c.c benchmarks/bench_parity.py benchmarks/results.json)
if grep -rnE '(/Users/[a-zA-Z0-9_-]+/|/home/[a-zA-Z0-9_-]+/|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY)' "${SCAN_FILES[@]}" >/dev/null 2>&1; then
    echo "FAIL: secret or personal filesystem path leak detected!"
    grep -rnE '(/Users/[a-zA-Z0-9_-]+/|/home/[a-zA-Z0-9_-]+/|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY)' "${SCAN_FILES[@]}"
    exit 1
fi
echo "PASS: zero secret or path leaks"

echo "ALL VERIFICATION GATES PASSED (exit 0)"
