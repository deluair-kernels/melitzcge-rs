# melitzcge-rs

Pure-Rust, zero-dependency, dynamic recursive and **Melitz (2003) / Balistreri-Hillberry-Rutherford (2011) / GTAP-HET** heterogeneous-firm Computable General Equilibrium (CGE) engine with an open-source **semismooth Fischer-Burmeister Newton-Krylov MCP solver** (GAMS/PATH replacement), **GDyn-style recursive capital dynamics**, **exact Huff-Hertel + Melitz Equivalent Variation (EV) welfare decomposition**, and **native GTAP `.har` / `.sl4` binary I/O**.

- **Zero external dependencies** in `melitzcge-core` (pure Rust `std`), `#![forbid(unsafe_code)]`, and zero `.unwrap()`/`.expect()` in library code.
- **Strict IEEE-754 `f64`** arithmetic with Neumaier compensated summation and deterministic Xoshiro256++ PRNG streams.
- **Exact Walras' Law closure** (`|walras_residual| < 1e-12`) across Armington/CET, Melitz heterogeneous firms, bilateral tariffs, CBAM carbon border adjustments, binding import quotas, minimum real wage floors, and GDyn international equity flows.

## Why `melitzcge-rs`?

Static Armington CGE models understate trade-policy welfare effects by 30–70% by omitting endogenous firm entry/exit, Pareto productivity selection, Dixit-Stiglitz love-of-variety gains, and capital accumulation. Commercial suites such as GEMPACK (RunGTAP/RunDyn) and GAMS/MPSGE+PATH lock policy teams into proprietary DSLs and binary formats. `melitzcge-rs` delivers the core mathematical machinery as a fast, auditable, MIT-licensed Rust library and CLI.

On the included `BHR-2x2` benchmark (identical Social Accounting Matrix, full tariff elimination), **Melitz global Equivalent Variation (`7.600`) is `1.468x` larger than static Armington (`5.177`)**—confirming a 31.9% static Armington understatement directly from first principles.

## Core Capabilities

| Module | Economic & Numerical Engine |
| :--- | :--- |
| `mcp.rs` | Semismooth Fischer-Burmeister Newton-Krylov MCP solver (`MCP(F, l, u)`) with Clarke B-subdifferential Jacobians, doubly-bounded Billups-Ferris reformulation, Levenberg-Marquardt damping, dense equilibrated LU + iterative refinement, and sparse CSR right-preconditioned GMRES(m). |
| `melitz.rs` | Exact Melitz (2003) / BHR (2011) / GTAP-HET heterogeneous-firm monopolistic competition: Pareto productivity distribution $G(\varphi)=1-(b_r/\varphi)^k$ ($k > \sigma - 1$), bilateral Zero-Cutoff-Profit ($\varphi^*_{r,d}$), MCP Free-Entry complementarity ($c_r f^e_r - \mathbb{E}[\pi_r] \ge 0 \perp M_r \ge 0$), Dixit-Stiglitz variety price index, and exact zero-profit resource exhaustion. |
| `trade.rs` | Calibrated-share Armington nested-CES trade blocks (smooth Cobb-Douglas limit $\sigma \to 1$) and Constant Elasticity of Transformation (CET) export supply blocks satisfying exact Euler/Hotelling identities. |
| `model.rs` | Multi-region, multi-sector general equilibrium engine mixing Armington+CET and Melitz sectors, bilateral tariffs, EU-style CBAM border adjustments ($\max(0, p^{\text{CO2}}_d - p^{\text{CO2}}_r) \cdot e^{\text{CO2}}_{r,s}$), binding import quotas ($\bar{q} - q \ge 0 \perp \mu \ge 0$), and regional minimum real wage floors ($w_r - \underline{w}_r \text{CPI}_r \ge 0 \perp u_r \ge 0$). |
| `dynamic.rs` | GDyn-style recursive dynamics: capital accumulation $K_{t+1} = (1-\delta)K_t + I_t$, adaptive expected RoR with `RORFLEX` dampening, Global Trust investment allocation, and international equity/foreign capital accounting ($\sum_r \text{NFI}_{r,t} \equiv 0$). |
| `welfare.rs` | Exact Hicksian Equivalent Variation $\text{EV}_r = \text{CPI}^0_r (U^1_r - U^0_r)$ with homotopy path-integral Huff-Hertel + Melitz decomposition into Allocative Efficiency, Terms of Trade, Endowment/Capital, Love-of-Variety, Productivity Selection, and Savings/NFI reconciliation. |
| `io.rs` | Native GEMPACK Fortran sequential binary `.har` (Header Array: `1C`, `RE`, `2R`, `2I`) and `.sl4` solution archive readers/writers, SAM JSON exporter, and deterministic calibrated benchmark constructors (`gtap3x3`, `bhr-melitz`, `bhr-armington`, `build_balanced_sam`). |

## Verified Same-Host Benchmarks & Numerical Parity

All numbers below are freshly measured on the same host (**Apple M5 Max, 18 cores, 36 GB RAM, macOS arm64**, `rustc 1.98.1`, `Apple clang 21.0.0 -O3 -march=native`, `Python 3.11.16`, `NumPy 2.4.2`, `SciPy 1.17.1`) and archived verbatim in [`benchmarks/results.json`](benchmarks/results.json).

### 1. Performance (Median Wall-Clock Time)

| Benchmark Workload | `melitzcge-rs` (Rust release) | C99 (`clang -O3`) | Python / NumPy / SciPy | Speedup vs Python/SciPy | Rust / C99 Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Kojima-Josephy 4D Nonlinear MCP** (analytical Jac) | **2.25 µs** | 1.00 µs | 83.17 µs | **37.0x** | 2.25x |
| **64D Nonlinear MCP** (FD Jacobian) | **0.119 ms** | 0.101 ms | 0.380 ms | **3.2x** | 1.18x |
| **BHR 2x2 Melitz Static CGE** (tariff elimination) | **0.205 ms** | — | 2.742 ms | **13.4x** | — |
| **GTAP-HET 3x3 Mixed (Armington+CET+Melitz) + CBAM** | **0.793 ms** | — | 9.347 ms | **11.8x** | — |
| **GDyn 3x3 10-Period Dynamic** (20 CGE solves: BAU + CF) | **18.64 ms** | — | — | — | — |
| **Scalable 6x5 Mixed Melitz CGE** (90 nonlinear vars) | **5.25 ms** | — | — | — | — |

### 2. Cross-Engine Numerical Parity (Rust vs Independent Python/SciPy via GTAP `.har`)

In `benchmarks/bench_parity.py`, Rust exports each calibrated SAM as a genuine binary GTAP `.har` file; Python independently decodes the Fortran unformatted records, recalibrates every parameter from scratch, solves via `scipy.optimize.root`, and compares against `melitzcge`:

| Parity Test | Max Abs Error (EV / Solution) | Max Abs Error (Wages) | Walras Residual (Rust) | Status |
| :--- | ---: | ---: | ---: | :--- |
| Kojima-Josephy 4D MCP | `1.55e-15` | — | — | **PASS** |
| BHR 2x2 Melitz Static CGE | `2.64e-11` | `3.73e-13` | `1.42e-13` | **PASS** |
| BHR 2x2 Armington Static CGE | `7.99e-13` | — | `0.00e0` | **PASS** |
| GTAP-HET 3x3 Mixed + EU CBAM | `5.13e-12` | `3.89e-13` | `8.53e-14` | **PASS** |

## Quickstart

```bash
# Build release binary and run full test suite
cargo test --release
cargo build --release

# 1. Static GTAP-HET 3x3 (Armington+CET + Melitz) tariff elimination + Huff-Hertel EV decomposition
./target/release/melitzcge solve-static --preset gtap3x3 --tariff-scale 0.0

# 2. Static Melitz + EU CBAM ($80/tCO2) + binding quota + SL4 solution archive export
./target/release/melitzcge solve-static --preset gtap3x3 --tariff-scale 0.5 --cbam-eu 80 --sl4-out out.sl4

# 3. Compare Melitz vs Static Armington on identical BHR 2x2 SAM
./target/release/melitzcge solve-static --preset bhr-melitz --tariff-scale 0.0
./target/release/melitzcge solve-static --preset bhr-armington --tariff-scale 0.0

# 4. GDyn 10-period recursive dynamic BAU vs counterfactual
./target/release/melitzcge solve-dynamic --preset gtap3x3 --periods 10 --tariff-scale 0.0

# 5. Native GTAP HAR binary export & inspection
./target/release/melitzcge har-export --preset gtap3x3 --out gtap3x3.har
./target/release/melitzcge har-inspect --path gtap3x3.har

# 6. Run full local verification suite (fmt, clippy, tests, CLI smoke, Python/SciPy parity, C bench, leak scan)
bash scripts/verify.sh
```

## Library Usage

```rust
use melitzcge_core::{
    CalibratedModel, McpConfig, PolicyShock, decompose_welfare, preset_gtap_3x3, solve_equilibrium,
};

fn main() -> melitzcge_core::Result<()> {
    let model = CalibratedModel::from_sam(preset_gtap_3x3()?)?;
    let cfg = McpConfig::default();

    let base_shock = PolicyShock::baseline(&model);
    let base_sol = solve_equilibrium(&model, &base_shock, &cfg, None)?;

    let mut cf_shock = base_shock.clone();
    cf_shock.tariffs.fill(0.0);
    cf_shock.carbon_price[1] = 80.0; // EU CBAM $80/tCO2

    let cf_sol = solve_equilibrium(&model, &cf_shock, &cfg, Some(&base_sol))?;
    let decomp = decompose_welfare(&model, &base_shock, &cf_shock, &base_sol, &cf_sol, 8, &cfg)?;

    println!("Global EV = {:.4}, Walras residual = {:.3e}", decomp.global_total_ev, cf_sol.walras_residual);
    Ok(())
}
```

## Honest Scope, Trade-offs & Current Limits

1. **Full GTAP 11 scale (`160 × 65`):** The core solver supports sparse CSR right-preconditioned GMRES(m) for large Jacobians (`n > 256`), while current Jacobian assembly inside `solve_equilibrium` uses finite differences over the full variable vector (`O(N)` evaluations). Scaling from `10×10` to full `160×65` GTAP 11 interactively will benefit from adding sparse graph-colored analytical/AD Jacobian assembly and ILU(0) preconditioning (straightforward next milestone).
2. **HAR multi-record chunking:** `io.rs` implements standard GEMPACK Fortran unformatted sequential records (`1C`, `RE`, `2R`, `2I`) cleanly for self-contained arrays. Legacy GEMPACK `.har` archives split across multiple 7-dimension continuation records (`ST` sparse headers / compressed headers) are not yet decoded.
3. **Final demand system:** Household demand currently uses calibrated CES (including Cobb-Douglas limit $\sigma \to 1$) rather than GTAP's non-homothetic CDE (Constant Difference of Elasticities) system; adding CDE is modular inside `model.rs` and `welfare.rs`.
4. **Single-threaded core:** `melitzcge-core` intentionally has zero external dependencies (`std` only) and runs single-threaded for deterministic bit-for-bit reproducibility; parallel Monte Carlo sensitivity sweeps can spawn `std::thread` workers over independent `PolicyShock` draws.

## License

MIT — see [`LICENSE`](LICENSE).
