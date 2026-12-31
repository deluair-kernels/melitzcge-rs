# melitzcge-rs

A Rust library and CLI for trade counterfactuals. A single equilibrium can combine heterogeneous firms, Armington sourcing, CET export supply, intermediate inputs, tariff revenue, carbon border charges, import quotas and real wage floors. A recursive simulation carries investment, capital ownership and expected returns between periods.

## An ICIO counterfactual

The [supplied 2020 extract](data/MANIFEST.md) contains six regions, six sectors and 216 origin–destination–sector flows. Every baseline tariff power is one. Multiplying those tariffs by zero leaves the economy unchanged. The example instead adds **five percentage points to every cross-region tariff**. It leaves domestic transactions untaxed.

| Account | Trillion USD |
| --- | ---: |
| Gross output | 166.488552 |
| Intermediate use | 84.438948 |
| Final demand | 82.049604 |
| Labor payments | 44.897512 |
| Capital payments | 37.152092 |
| Cross-region sales | 13.792822 |

Gross output includes intermediate use. Cross-region sales are a subset of sales and should not be added to output. The source groups are retained as supplied. The original OECD release and aggregation concordance could not be confirmed.

| Region | Simulated EV, billion baseline USD |
| --- | ---: |
| USA | +26.986 |
| CHN | -41.662 |
| EUR | -34.400 |
| IND | -0.606 |
| EAP | -30.702 |
| ROW | +34.174 |
| **Total** | **-46.210** |

EV measures the change in real household consumption at initial prices. The simulation gives gains for USA and ROW and losses for the other four regions. The total is a sum of regional money measures before rounding. These results depend on the following assumptions.

* The extract combines consumption and investment. The CLI assigns 25% of each final-demand cell to investment by default. Regional savings equal income less consumption. Regional investment shares allocate the global savings pool, allowing initial investment and savings to differ.
* HMF and LMF use Melitz competition with substitution elasticity 3.8 and Pareto shape 4.582. The calibration assumes 80% domestic participation and export participation of `0.15 + 0.45 sqrt(flow / largest origin flow)` within each sector. These assumptions identify fixed costs and iceberg factors conditional on the model. The SAM alone cannot identify them.
* Other sectors use domestic/import and partner elasticities of 2 and 4. Value-added and consumption elasticities are 0.8 and 0.85. Emissions intensities are unavailable in the extract, so the CLI rejects carbon charges on this dataset.
* The recursive example uses annual depreciation of 5%, labor growth of 1%, productivity growth of 1.5%, initial foreign ownership of 10% and a 3% discount rate. Capital payments proxy for the initial stock at a unit rental price. These are illustrative settings.

## Run locally

Use Rust edition 2024 with Cargo. The default `files` feature enables CSV and JSON. Build the solver with the standard library alone using `cargo build -p melitzcge-core --no-default-features`.

```sh
cargo build --release
bin=target/release/melitzcge
"$bin" solve-static --icio data --import-tariff 0.05 --json
"$bin" solve-static --icio data --quota 0.012 --wage-floor 1.01 --json
"$bin" solve-dynamic --icio data --periods 5 --import-tariff 0.05 --json
"$bin" sam-export --icio data --investment-share 0.25 > /tmp/sam.json
"$bin" solve-static --sam /tmp/sam.json --import-tariff 0.05 --json
"$bin" har-export --icio data --out /tmp/icio.har
"$bin" har-inspect --path /tmp/icio.har
```

The quota applies to the first sector from the first to the second region (USA to CHN, AGR here). The wage floor applies in the first region. In the recursive example period zero is the baseline and the policy starts in period one. For other links, phased policies or foreign rent sharing, use `PolicyShock` and `DynamicConfig`. The CLI scales existing tariffs by `--tariff-scale` (default zero) before adding `--import-tariff`. Use scale one to retain existing tariffs in a custom SAM.

`SamDataset::from_icio_dir` reads the three named tables using keys. Region and sector order follow their first appearance in the factors table. Missing amounts, NaNs, duplicates, incomplete grids and accounting violations fail calibration. Use the exported JSON as a schema for different sector structures, elasticities or investment bundles. Arrays are row-major. Intermediate use is indexed by region, input and using sector. Trade is indexed by sector, origin and destination.

## Same-host measurements

[Raw measurements and checksums](benchmarks/results.json) from an Apple M5 Max, 18 cores, 36 GiB, macOS arm64. Rust 1.98.1 used release optimization, fat LTO, one codegen unit and native CPU targeting. Apple Clang 21.0.0 used C99 with `-O3 -mcpu=native -pthread`. References were Python 3.12.14 with NumPy 2.6.0 and SciPy 1.18.1, and R 4.6.2.

Each row reports the median of nine in-process measurements after a warm-up. Relative time is the engine's median divided by Rust's. Error is the maximum absolute difference across all compared outputs. The checksum is their arithmetic mean. Process launch, file I/O, compilation and calibration are outside kernel timing.

| Workload | Engine | Median ms | Relative time | Max error | Checksum difference |
| --- | --- | ---: | ---: | ---: | ---: |
| Capacity | Rust | 1.275625 | 1.0000× | 0.000e+00 | 0.000e+00 |
| Capacity | Clang C99 | 1.270000 | 0.9956× | 0.000e+00 | 0.000e+00 |
| Capacity | NumPy | 7.180291 | 5.6288× | 2.487e-14 | 0.000e+00 |
| Capacity | R | 99.000000 | 77.6090× | 2.487e-14 | 0.000e+00 |
| Equilibrium | Rust | 4.099500 | 1.0000× | 0.000e+00 | 0.000e+00 |
| Equilibrium | SciPy | 78.573250 | 19.1665× | 6.581e-13 | 2.220e-15 |

**Capacity** uses the bilateral supply shares to allocate each destination's intermediate and final purchases by origin. For each ordered pair of 36 activities, one capacity falls by 5%, 10%, 15% or 20% and one final-demand component rises by 10%. Other ceilings are twice baseline output. This gives 5,184 scenarios and 186,624 output cells from one observed year. Each engine runs 32 projected Gauss-Seidel sweeps from zero on `x = min(cap, Ax + f)`, with the diagonal divided out. The harness also checks the fixed-point residual. C and Rust use 12 workers and blocks of 24 scenarios, including worker startup. NumPy and R vectorize over scenarios. Clang was slightly faster than Rust. Rust's speedup over NumPy fell below 10×.

**Equilibrium** times one nonlinear counterfactual solve on the calibrated SAM. SciPy solves the interior equations with `optimize.root`. The comparison covers all 102 unknowns, six CPIs and six regional EVs. Baseline and welfare path solves are excluded from kernel timing. The C and R comparisons cover the capacity problem only. No proprietary solver was timed.

```sh
# Local gate. Requires Clang, Python 3.11+ with NumPy and SciPy, and optionally Rscript.
./scripts/verify.sh

# Regenerate the receipt with Rscript on PATH to include R.
export RUSTFLAGS="-C target-cpu=native" OPENBLAS_NUM_THREADS=12 VECLIB_MAXIMUM_THREADS=12
cargo build --locked --release --bin melitzcge --example icio
python3 benchmarks/bench_parity.py
```

The local gate reruns parity at an absolute tolerance of `1e-10` and checks the archived table independently of timing noise. Regenerating the receipt requires refreshing the measured rows above. The built-in presets and CLI `bench` command remain synthetic regression examples.

## Methods and limits

* The MCP solver uses a semismooth Fischer-Burmeister reformulation. Newton steps use dense pivoted LU or restarted CSR GMRES with diagonal right preconditioning. A singular LU falls back to column-pivoted Householder QR. The equilibrium Jacobian still uses dense finite differences before sparse conversion. Full global GTAP scale has not been demonstrated.
* The recursive closure uses `K_next = (1 − depreciation) K + real investment`. Expected returns adjust toward realized rental returns with a capital-growth penalty. Foreign claims share a pooled portfolio, with income based on lagged rents. This is a simplified GDyn-style closure.
* The [Huff–Hertel approach](https://www.gtap.agecon.purdue.edu/resources/res_display.asp?RecordID=308) motivates the welfare channels. This implementation uses the exact discrete product rule on solved steps. It separates distortion volumes, FOB price changes, factor and technology effects, destination variety, origin selection, substitution, and savings and transfers. The CLI reports the discrepancy against endpoint EV. Finite-step substitution enters the Melitz price differences, so individual components depend on the path and step count. The model uses homothetic CES demand. It does not estimate a regression or sampling uncertainty.
* GEMPACK version 1 support covers little-endian 1C, 2I, 2R, and full or sparse RE/RL arrays. `har-export` writes single-precision tables, folding trailing axes into columns. Use JSON for full precision and model parameters. `sl4-read --path FILE` extracts cumulative solution vectors in set order. It omits subtotal solutions. The older `--sl4-out` writes a project-specific f64 archive for `Sl4Archive`. It cannot produce a RunGTAP solution file. See the [ledger](docs/CODEBASE_LEDGER.md) for interoperability checks.

[MIT license](LICENSE)
