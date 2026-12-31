# Codebase Ledger — `melitzcge-rs`

Authoritative architectural map, numerical invariants, and module ledger for `melitzcge-rs`.

## Workspace Layout

```
melitzcge-rs/
├── Cargo.toml                         # Workspace root (edition 2024, release LTO=thin)
├── LICENSE                            # MIT
├── README.md                          # Verified benchmarks, quickstart, honest limits
├── docs/CODEBASE_LEDGER.md            # This architectural ledger
├── scripts/verify.sh                  # 100% local CI verification gate (exit 0 required)
├── benchmarks/
│   ├── bench_c.c                      # Symmetric C99 (-O3) Fischer-Burmeister MCP silicon benchmark
│   ├── bench_parity.py                # Python/NumPy/SciPy parity + HAR interop + benchmark harness
│   └── results.json                   # Real same-host measured benchmark & parity receipt
└── crates/
    ├── melitzcge-core/                # Pure Rust std, #![forbid(unsafe_code)], 0 deps, 0 unwrap/expect
    │   ├── src/lib.rs                 # Public API re-exports
    │   ├── src/error.rs               # Typed CgeError enum + Result<T>
    │   ├── src/math.rs                # Neumaier summation, Xoshiro256++, equilibrated LU, CSR + GMRES(m)
    │   ├── src/mcp.rs                 # Semismooth Fischer-Burmeister Newton-Krylov MCP solver
    │   ├── src/trade.rs               # Calibrated-share CES, nested Armington, CET revenue/supply
    │   ├── src/melitz.rs              # Melitz (2003)/BHR (2011)/GTAP-HET Pareto heterogeneous firms
    │   ├── src/model.rs               # Multi-region multi-sector CGE MCP engine (tariffs/CBAM/quotas/wages)
    │   ├── src/dynamic.rs             # GDyn recursive capital accumulation, adaptive RoR, Global Trust equity
    │   ├── src/welfare.rs             # Exact Hicksian EV & homotopy Huff-Hertel + Melitz decomposition
    │   ├── src/io.rs                  # Native GTAP HAR & SL4 binary I/O, JSON export, SAM presets
    │   └── tests/cge_suite.rs         # 13 comprehensive analytical, parity, dynamic, and I/O tests
    └── melitzcge-cli/                 # Depends strictly on melitzcge-core only
        └── src/main.rs                # CLI: solve-static, solve-dynamic, mcp-demo, har-export/inspect, bench
```

## Key Mathematical & Numerical Invariants

1. **Zero-Dependency & Memory-Safety Guarantee:** `crates/melitzcge-core/Cargo.toml` has an empty `[dependencies]` table and enforces `#![forbid(unsafe_code)]`. All fallible paths return `Result<T, CgeError>`; `scripts/verify.sh` enforces zero `.unwrap()` / `.expect()` in library source.
2. **Doubly-Bounded Fischer-Burmeister MCP Formulation (`mcp.rs`):**
   - Free: $\Phi_i = -F_i(x)$
   - Lower-bounded ($l_i > -\infty, u_i = +\infty$): $\Phi_i = \phi(x_i - l_i, F_i(x))$
   - Upper-bounded ($l_i = -\infty, u_i < +\infty$): $\Phi_i = -\phi(u_i - x_i, -F_i(x))$
   - Doubly-bounded ($l_i < u_i$ finite): $\Phi_i = \phi(x_i - l_i, \phi(u_i - x_i, -F_i(x)))$ (Billups-Ferris sign-consistent formulation where interior $\nabla \Phi_i = -\nabla F_i$).
   - At degenerate kinks $(0,0)$, Clarke subgradient uses $(1/\sqrt{2} - 1, 1/\sqrt{2} - 1) \in \partial_B \phi(0,0)$.
3. **Exact Melitz Resource Exhaustion (`melitz.rs`):**
   - Variable cost $\frac{\sigma-1}{\sigma} R_r$ + bilateral fixed market-access cost $\frac{k-\sigma+1}{k\sigma} R_r$ + sunk entry cost $\frac{\sigma-1}{k\sigma} R_r = R_r$ identically.
   - Calibration requires $k > \sigma - 1 + 0.05$ and $\sigma > 1.05$; violates cleanly with `CgeError::InvalidParameter`.
4. **Exact Walras' Law Closure (`model.rs`):**
   - Region-0 capital market clearing is dropped and replaced by exact numeraire $\text{CPI}_0 - 1 = 0$.
   - The dropped region-0 capital excess demand is computed independently and exposed as `EquilibriumSolution::walras_residual` (verified $< 10^{-12}$ on all presets and counterfactuals).
5. **GDyn Stock-Flow & Equity Identities (`dynamic.rs`):**
   - Every period enforces $K_{r,t+1} = (1 - \delta_r) K_{r,t} + I_{r,t}$, $K^{\text{dom}}_{r,t} + K^{\text{for}}_{r,t} = K_{r,t}$, $\sum_r \theta^{\text{trust}}_{r,t} = 1$, and $\sum_r \text{NFI}_{r,t} = 0$.
6. **Huff-Hertel + Melitz EV Decomposition (`welfare.rs`):**
   - Integrates along $M$-step solved homotopy path $\lambda \in [0, 1]$ from base to counterfactual, decomposing Hicksian $\text{EV}_r = \text{CPI}^0_r (U^1_r - U^0_r)$ into Allocative Efficiency, Terms of Trade (globally zero-sum up to CPI deflator differences), Endowment/Capital, Melitz Love-of-Variety, Melitz Productivity Selection, and Savings/NFI reconciliation (`component_sum() == total_ev` to `< 1e-12`).
7. **Local-Only CI Policy:** Zero GitHub-hosted workflow files (`.github/workflows/` absent). All verification runs locally via `bash scripts/verify.sh`.

## Known Gotchas & Design Choices

- **Dense LU Inner Loop (`math.rs`):** Uses `split_at_mut` + zipped slice iterators to eliminate bounds checking in safe Rust, bringing 64D nonlinear MCP within `1.18x` of `clang -O3 -march=native` C99.
- **Kojima-Josephy Dual Solutions:** Kojima-Josephy (1979) has two exact analytical solutions: non-degenerate `(1, 0, 3, 0)` (reached from `(1,1,1,1)`) and degenerate `(sqrt(6)/2, 0, 0, 0.5)` (reached from `(1.2, 0, 0, 0.6)` where $x_2 = F_2(x^*) = 0$). Both are verified in `tests/cge_suite.rs`.
- **HAR Binary Layout (`io.rs`):** Uses standard 4-byte little-endian Fortran record prefix/suffix markers around header name, 84+ byte descriptor, and typed payload (`1C`, `RE`, `2R`, `2I`), verified cross-language by independent Python `struct.unpack` decoding in `benchmarks/bench_parity.py`.
