//! `melitzcge-core`: Production-grade, zero-dependency, pure-Rust dynamic recursive and
//! Melitz heterogeneous-firm Computable General Equilibrium (CGE) engine with semismooth
//! Fischer-Burmeister Newton-Krylov MCP solver, GDyn capital dynamics, Huff-Hertel EV
//! welfare decomposition, and native GTAP HAR/SL4 binary I/O.

#![forbid(unsafe_code)]

pub mod dynamic;
pub mod error;
pub mod io;
pub mod math;
pub mod mcp;
pub mod melitz;
pub mod model;
pub mod trade;
pub mod welfare;

pub use dynamic::{
    DynamicComparison, DynamicConfig, DynamicPeriodState, DynamicTrajectory,
    run_dynamic_counterfactual, run_dynamic_trajectory,
};
pub use error::{CgeError, Result};
pub use io::{
    HarData, HarFile, HarHeader, Sl4Archive, build_balanced_sam, preset_bhr_2x2, preset_gtap_3x3,
    sam_to_json,
};
pub use math::{
    CsrMatrix, DeterministicRng, neumaier_dot, neumaier_sum, norm_inf, norm2, solve_dense_lu,
    solve_sparse_gmres,
};
pub use mcp::{
    LinearBackend, McpConfig, McpSolution, fischer_burmeister, fischer_burmeister_grad, solve_mcp,
    solve_mcp_with_jacobian,
};
pub use melitz::{MelitzSectorParams, MelitzSectorState};
pub use model::{
    BilateralQuota, CalibratedModel, EquilibriumSolution, PolicyShock, SamDataset, SectorStructure,
    solve_equilibrium,
};
pub use trade::{
    armington_nested_block, ces_demands, ces_unit_cost, cet_supplies, cet_unit_revenue,
};
pub use welfare::{
    RegionalWelfareDecomp, WelfareDecomposition, compute_exact_ev, decompose_welfare,
};
