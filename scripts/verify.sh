#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "Checking repository hygiene"
junk='(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.events\.jsonl|\.last\.md|[^/]*\.(log|DONE|dta)|target/.*|__pycache__/.*)$'
if git ls-files | grep -E "$junk|^\.github/workflows/.*\.ya?ml$"; then
    echo "Tracked runner files or hosted CI configuration" >&2
    exit 1
fi
for file in .github/workflows/*.yml .github/workflows/*.yaml; do
    [[ ! -f "$file" ]] || exit 1
done
for file in .status .prompt.txt .runner.sh .run.log .events.jsonl .last.md example.DONE target/x __pycache__/x x.log tmp.dta; do
    git check-ignore -q "$file"
done
git diff --check
git diff --cached --check
if git ls-files -z | xargs -0 wc -c | awk '$2!="total" && $1>3000000 {print;found=1} END {exit !found}'; then
    echo "Tracked file exceeds 3 MB" >&2
    exit 1
fi

echo "Checking safe Rust and dependency-free core without optional file readers"
grep -q '^#!\[forbid(unsafe_code)\]' crates/melitzcge-core/src/lib.rs
if grep -rnE '\.(unwrap|expect)\(' crates/melitzcge-core/src/; then exit 1; fi
[[ "$(cargo tree --locked -p melitzcge-core --no-default-features --edges normal | wc -l)" -eq 1 ]]
cargo fmt --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo check --locked -p melitzcge-core --no-default-features
export RUSTFLAGS="-C target-cpu=native"
export OPENBLAS_NUM_THREADS=12 VECLIB_MAXIMUM_THREADS=12
cargo test --locked --workspace --release
cargo build --locked --release --bin melitzcge --example icio

echo "Checking CLI and archive paths"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cli=target/release/melitzcge
"$cli" mcp-demo --json >/dev/null
"$cli" solve-static --preset gtap3x3 --tariff-scale 0.5 --cbam-eu 80 --sl4-out "$tmp/model.sl4" --json >/dev/null
"$cli" har-inspect --path "$tmp/model.sl4" >/dev/null
"$cli" solve-dynamic --icio data --periods 5 --import-tariff 0.05 --json >/dev/null
"$cli" har-export --icio data --out "$tmp/data.har" >/dev/null
"$cli" har-inspect --path "$tmp/data.har" >/dev/null

echo "Checking empirical parity and benchmark receipt"
for py in "${PYTHON_BIN:-}" /tmp/sota-venv/bin/python .venv/bin/python python3; do
    if [[ -n "$py" ]] && "$py" -c "import numpy, scipy" 2>/dev/null; then
        break
    fi
done
"$py" benchmarks/bench_parity.py --check-only

echo "Checking for private paths and credentials"
if grep -rnE '(/Users/[a-zA-Z0-9_-]+/|/home/[a-zA-Z0-9_-]+/|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY)' --exclude='*.pyc' Cargo.toml README.md LICENSE docs/ scripts/ crates/ benchmarks/ data/; then
    exit 1
fi
echo "All local gates passed"
