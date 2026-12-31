//! Comprehensive integration & analytical verification suite for `melitzcge-core`.

use melitzcge_core::{
    BilateralQuota, CalibratedModel, CgeError, CsrMatrix, DynamicConfig, HarData, HarFile,
    LinearBackend, McpConfig, MelitzSectorParams, PolicyShock, SectorStructure, Sl4Archive,
    armington_nested_block, build_balanced_sam, ces_demands, ces_unit_cost, cet_supplies,
    cet_unit_revenue, compute_exact_ev, decompose_welfare, fischer_burmeister, neumaier_dot,
    neumaier_sum, preset_bhr_2x2, preset_gtap_3x3, run_dynamic_counterfactual, solve_dense_lu,
    solve_equilibrium, solve_mcp, solve_mcp_with_jacobian, solve_sparse_gmres,
};

#[test]
fn test_neumaier_compensated_summation_and_dot() {
    // Classic catastrophic cancellation stress test
    let vals = [1.0, 1e16, 1.0, -1e16];
    let s = neumaier_sum(&vals);
    assert!((s - 2.0).abs() < 1e-12, "expected 2.0, got {s}");

    let a = [1.0, 1e8, 1.0, -1e8];
    let b = [1.0, 1e8, 1.0, 1e8];
    let d = neumaier_dot(&a, &b).expect("dot");
    assert!((d - 2.0).abs() < 1e-12, "expected 2.0, got {d}");
}

#[test]
fn test_dense_lu_and_sparse_gmres_parity() {
    let n = 12;
    let mut a = vec![0.0_f64; n * n];
    let mut b = vec![0.0_f64; n];
    for i in 0..n {
        a[i * n + i] = 4.5 + 0.1 * (i as f64);
        if i > 0 {
            a[i * n + i - 1] = -1.1;
        }
        if i + 1 < n {
            a[i * n + i + 1] = -0.9;
        }
        b[i] = (i as f64 + 1.0) * 0.5;
    }

    let x_lu = solve_dense_lu(n, &a, &b).expect("dense LU");
    let csr = CsrMatrix::from_dense(n, n, &a, 1e-15).expect("csr");
    let x_gmres = solve_sparse_gmres(&csr, &b, 1e-13, 12, 100).expect("gmres");

    for i in 0..n {
        assert!(
            (x_lu[i] - x_gmres[i]).abs() < 1e-11,
            "LU vs GMRES mismatch at {i}: {} vs {}",
            x_lu[i],
            x_gmres[i]
        );
    }

    // Singular matrix must return typed SingularMatrix error without panicking
    let singular = [1.0, 2.0, 2.0, 4.0];
    let err = solve_dense_lu(2, &singular, &[1.0, 2.0]).unwrap_err();
    assert!(matches!(err, CgeError::SingularMatrix { .. }));
}

#[test]
fn test_mcp_kojima_josephy_exact_closed_form() {
    // Kojima-Josephy (1979) 4D nonlinear complementarity problem
    // Exact analytical solution: x* = (sqrt(6)/2, 0, 0, 0.5)
    let f = |x: &[f64]| {
        Ok(vec![
            3.0 * x[0] * x[0] + 2.0 * x[0] * x[1] + 2.0 * x[1] * x[1] + x[2] + 3.0 * x[3] - 6.0,
            2.0 * x[0] * x[0] + x[0] + x[1] * x[1] + 10.0 * x[2] + 2.0 * x[3] - 2.0,
            3.0 * x[0] * x[0] + x[0] * x[1] + 2.0 * x[1] * x[1] + 2.0 * x[2] + 9.0 * x[3] - 9.0,
            x[0] * x[0] + 3.0 * x[1] * x[1] + 2.0 * x[2] + 3.0 * x[3] - 3.0,
        ])
    };
    let jac = |x: &[f64]| {
        Ok(vec![
            6.0 * x[0] + 2.0 * x[1],
            2.0 * x[0] + 4.0 * x[1],
            1.0,
            3.0,
            4.0 * x[0] + 1.0,
            2.0 * x[1],
            10.0,
            2.0,
            6.0 * x[0] + x[1],
            x[0] + 4.0 * x[1],
            2.0,
            9.0,
            2.0 * x[0],
            6.0 * x[1],
            2.0,
            3.0,
        ])
    };

    let cfg = McpConfig {
        tolerance: 1e-12,
        ..McpConfig::default()
    };
    let lower = [0.0; 4];
    let upper = [f64::INFINITY; 4];

    // Kojima-Josephy has two exact analytical solutions:
    // 1) Non-degenerate solution x* = (1, 0, 3, 0) from x0 = (1, 1, 1, 1)
    let x0_nondeg = [1.0, 1.0, 1.0, 1.0];
    let sol_ana =
        solve_mcp_with_jacobian(&x0_nondeg, &lower, &upper, &cfg, f, jac).expect("MCP ana");
    let sol_fd = solve_mcp(&x0_nondeg, &lower, &upper, &cfg, f).expect("MCP fd");
    let expected_nondeg = [1.0, 0.0, 3.0, 0.0];
    for (i, &exp) in expected_nondeg.iter().enumerate() {
        assert!(
            (sol_ana.x[i] - exp).abs() < 1e-10,
            "non-degenerate analytical MCP mismatch at {i}: {} vs {exp}",
            sol_ana.x[i]
        );
        assert!(
            (sol_fd.x[i] - exp).abs() < 1e-9,
            "non-degenerate FD MCP mismatch at {i}: {} vs {exp}",
            sol_fd.x[i]
        );
    }
    assert!(sol_ana.residual_inf < 1e-12);

    // 2) Famous degenerate solution x* = (sqrt(6)/2, 0, 0, 0.5) where x_2 == F_2(x*) == 0
    let x0_deg = [1.2, 0.0, 0.0, 0.6];
    let sol_deg = solve_mcp_with_jacobian(&x0_deg, &lower, &upper, &cfg, f, jac).expect("MCP deg");
    let expected_deg = [6.0_f64.sqrt() / 2.0, 0.0, 0.0, 0.5];
    for (i, &exp) in expected_deg.iter().enumerate() {
        assert!(
            (sol_deg.x[i] - exp).abs() < 1e-10,
            "degenerate MCP mismatch at {i}: {} vs {exp}",
            sol_deg.x[i]
        );
    }
    assert!(sol_deg.residual_inf < 1e-12);
    assert!((fischer_burmeister(0.0, 5.0)).abs() < 1e-15);
    assert!((fischer_burmeister(3.0, 0.0)).abs() < 1e-15);
}

#[test]
fn test_mcp_doubly_bounded_box_complementarity() {
    // 3D doubly-bounded MCP on [0, 1]^3:
    // F0(x) = x0 - 2.0  => wants x0 = 2.0, hits upper bound x0 = 1.0 with F0 = -1.0 <= 0
    // F1(x) = x1 + 1.5  => wants x1 = -1.5, hits lower bound x1 = 0.0 with F1 = +1.5 >= 0
    // F2(x) = 2*x2 - x0 + 0.2 => interior x2 = (1.0 - 0.2)/2 = 0.4 with F2 = 0
    let f = |x: &[f64]| Ok(vec![x[0] - 2.0, x[1] + 1.5, 2.0 * x[2] - x[0] + 0.2]);
    let cfg = McpConfig {
        tolerance: 1e-12,
        ..McpConfig::default()
    };
    let sol = solve_mcp(
        &[0.5, 0.5, 0.5],
        &[0.0, 0.0, 0.0],
        &[1.0, 1.0, 1.0],
        &cfg,
        f,
    )
    .expect("box MCP");
    assert!((sol.x[0] - 1.0).abs() < 1e-11);
    assert!(sol.x[1].abs() < 1e-11);
    assert!((sol.x[2] - 0.4).abs() < 1e-11);
    assert!(sol.f_val[0] <= 1e-11);
    assert!(sol.f_val[1] >= -1e-11);
    assert!(sol.f_val[2].abs() < 1e-11);
}

#[test]
fn test_mcp_sparse_gmres_backend() {
    let n = 20;
    let cfg = McpConfig {
        tolerance: 1e-10,
        linear_backend: LinearBackend::SparseGmres,
        ..McpConfig::default()
    };
    let sol = solve_mcp(
        &vec![0.5; n],
        &vec![0.0; n],
        &vec![f64::INFINITY; n],
        &cfg,
        |x| {
            let mut out = vec![0.0; n];
            for i in 0..n {
                let mut v = 4.0 * x[i] + 0.1 * x[i].powi(3);
                if i > 0 {
                    v -= x[i - 1];
                }
                if i + 1 < n {
                    v -= x[i + 1];
                }
                out[i] = v + if i % 2 == 0 { -1.5 } else { 0.8 };
            }
            Ok(out)
        },
    )
    .expect("sparse GMRES MCP");
    assert!(sol.converged);
    assert!(sol.residual_inf < 1e-10);
}

#[test]
fn test_ces_cobb_douglas_and_cet_euler_identities() {
    let shares = [0.35, 0.45, 0.20];
    let prices = [1.25, 0.85, 1.40];
    let base = [1.0, 1.0, 1.0];
    let q = 250.0;

    for sigma in [0.5, 1.0, 1.0 + 1e-9, 3.8] {
        let p = ces_unit_cost(&shares, &prices, &base, sigma).expect("ces");
        let x = ces_demands(&shares, &prices, &base, sigma, q, p).expect("demands");
        let spend: f64 = prices.iter().zip(x.iter()).map(|(&pi, &xi)| pi * xi).sum();
        assert!(
            (spend - p * q).abs() < 1e-11,
            "CES Euler identity violated for sigma={sigma}: {spend} vs {}",
            p * q
        );
    }

    // Armington nested block Euler identity
    let (p_comp, _p_imp, q_bilat) = armington_nested_block(
        0,
        0.6,
        &[0.0, 0.55, 0.45],
        &[1.1, 1.35, 0.95],
        &[1.0, 1.12, 1.08],
        2.5,
        5.0,
        100.0,
    )
    .expect("armington");
    let spend_arm: f64 = [1.1, 1.35, 0.95]
        .iter()
        .zip(q_bilat.iter())
        .map(|(&p, &qi)| p * qi)
        .sum();
    assert!((spend_arm - p_comp * 100.0).abs() < 1e-11);

    // CET Hotelling revenue identity
    let cet_shares = [0.7, 0.3];
    let cet_p = [1.15, 0.92];
    let p_rev = cet_unit_revenue(&cet_shares, &cet_p, &[1.0, 1.0], 2.5).expect("cet");
    let y = cet_supplies(&cet_shares, &cet_p, &[1.0, 1.0], 2.5, 180.0, p_rev).expect("cet_sup");
    let rev: f64 = cet_p.iter().zip(y.iter()).map(|(&p, &yi)| p * yi).sum();
    assert!((rev - p_rev * 180.0).abs() < 1e-11);
}

#[test]
fn test_melitz_exact_benchmark_and_resource_exhaustion() {
    let base_fob = [120.0, 35.0, 25.0, 30.0, 150.0, 40.0, 20.0, 38.0, 110.0];
    let base_wedges = [1.0, 1.15, 1.10, 1.12, 1.0, 1.08, 1.14, 1.09, 1.0];
    let mp = MelitzSectorParams::calibrate(3, 3.8, 4.582, &base_fob, &base_wedges)
        .expect("melitz calibrate");

    let mut e_dest = [0.0; 3];
    for d in 0..3 {
        for r in 0..3 {
            e_dest[d] += base_wedges[r * 3 + d] * base_fob[r * 3 + d];
        }
    }

    let st = mp
        .evaluate(&[1.0; 3], &e_dest, &[1.0; 3], &[1.0; 3], &base_wedges)
        .expect("melitz eval");

    for d in 0..3 {
        assert!(
            (st.implied_price_index[d] - 1.0).abs() < 1e-13,
            "P_d != 1.0 at benchmark: {}",
            st.implied_price_index[d]
        );
        assert!(
            st.free_entry_residual[d].abs() < 1e-12,
            "FE residual != 0 at benchmark: {}",
            st.free_entry_residual[d]
        );
    }

    // Exact zero-profit resource exhaustion: origin input demand * c_r == sum_d V_fob[r, d]
    for r in 0..3 {
        let rev_r: f64 = (0..3).map(|d| st.bilateral_fob_value[r * 3 + d]).sum();
        assert!(
            (st.total_input_demand[r] - rev_r).abs() < 1e-12,
            "Melitz resource exhaustion violated in region {r}: {} vs {rev_r}",
            st.total_input_demand[r]
        );
    }

    // Invalid Pareto k <= sigma - 1 must fail cleanly
    let err = MelitzSectorParams::calibrate(3, 3.8, 2.5, &base_fob, &base_wedges).unwrap_err();
    assert!(matches!(
        err,
        CgeError::InvalidParameter {
            name: "pareto_k",
            ..
        }
    ));
}

#[test]
fn test_gtap_3x3_benchmark_replication_and_walras_law() {
    let sam = preset_gtap_3x3().expect("gtap3x3");
    let model = CalibratedModel::from_sam(sam).expect("calibrate");
    let shock = PolicyShock::baseline(&model);
    let cfg = McpConfig {
        tolerance: 1e-12,
        ..McpConfig::default()
    };
    let sol = solve_equilibrium(&model, &shock, &cfg, None).expect("baseline solve");

    assert!(sol.mcp.converged);
    assert!(
        sol.walras_residual.abs() < 1e-10,
        "Walras residual too large: {:.3e}",
        sol.walras_residual
    );
    for r in 0..3 {
        assert!((sol.wage[r] - 1.0).abs() < 1e-10);
        assert!((sol.rental[r] - 1.0).abs() < 1e-10);
        assert!((sol.cpi[r] - 1.0).abs() < 1e-10);
    }
    for &p in &sol.composite_price {
        assert!((p - 1.0).abs() < 1e-10);
    }
    for &m in &sol.melitz_entry_mass {
        assert!((m - 1.0).abs() < 1e-10);
    }
}

#[test]
fn test_melitz_amplifies_trade_liberalization_welfare_over_armington() {
    // Compare identical 2x2 SAM with Melitz vs Static Armington under full tariff elimination
    let m_mel = CalibratedModel::from_sam(preset_bhr_2x2(true).expect("bhr mel")).expect("cal");
    let m_arm = CalibratedModel::from_sam(preset_bhr_2x2(false).expect("bhr arm")).expect("cal");
    let cfg = McpConfig::default();

    let base_mel = PolicyShock::baseline(&m_mel);
    let mut cf_mel = base_mel.clone();
    cf_mel.tariffs.fill(0.0);

    let base_arm = PolicyShock::baseline(&m_arm);
    let mut cf_arm = base_arm.clone();
    cf_arm.tariffs.fill(0.0);

    let sol_m0 = solve_equilibrium(&m_mel, &base_mel, &cfg, None).expect("mel0");
    let sol_m1 = solve_equilibrium(&m_mel, &cf_mel, &cfg, Some(&sol_m0)).expect("mel1");
    let sol_a0 = solve_equilibrium(&m_arm, &base_arm, &cfg, None).expect("arm0");
    let sol_a1 = solve_equilibrium(&m_arm, &cf_arm, &cfg, Some(&sol_a0)).expect("arm1");

    let ev_mel: f64 = compute_exact_ev(&sol_m0, &sol_m1).iter().sum();
    let ev_arm: f64 = compute_exact_ev(&sol_a0, &sol_a1).iter().sum();

    assert!(
        ev_arm > 0.0,
        "Armington tariff elimination EV must be > 0, got {ev_arm}"
    );
    assert!(
        ev_mel > ev_arm * 1.15,
        "Melitz EV ({ev_mel:.4}) should materially exceed static Armington EV ({ev_arm:.4})"
    );
    assert!(sol_m1.walras_residual.abs() < 1e-9);
    assert!(sol_a1.walras_residual.abs() < 1e-9);

    // Verify exact Huff-Hertel + Melitz welfare decomposition reconciles identically
    let decomp =
        decompose_welfare(&m_mel, &base_mel, &cf_mel, &sol_m0, &sol_m1, 8, &cfg).expect("decomp");
    for reg in &decomp.regions {
        assert!(
            (reg.component_sum() - reg.total_ev).abs() < 1e-11,
            "welfare components did not sum to total_ev"
        );
    }
    assert!(
        decomp.global_melitz_variety + decomp.global_melitz_selection > 0.0,
        "Melitz extensive/selection gains must be positive under tariff elimination"
    );
}

#[test]
fn test_cbam_binding_quota_and_wage_floor_mcp() {
    let model = CalibratedModel::from_sam(preset_gtap_3x3().expect("gtap3x3")).expect("cal");
    let cfg = McpConfig::default();
    let base = PolicyShock::baseline(&model);
    let base_sol = solve_equilibrium(&model, &base, &cfg, None).expect("base");

    // 1. CBAM shock: EU imposes $100/tCO2 carbon border adjustment
    let mut cbam_shock = base.clone();
    cbam_shock.carbon_price[1] = 100.0;
    let cbam_sol = solve_equilibrium(&model, &cbam_shock, &cfg, Some(&base_sol)).expect("cbam");
    assert!(
        cbam_sol.cbam_revenue[1] > 0.0,
        "EU CBAM revenue should be > 0"
    );
    assert!(cbam_sol.walras_residual.abs() < 1e-9);

    // 2. Binding bilateral import quota (tighten Agri USA -> EU flow to 75% of benchmark)
    let ti = model.sam.trade_idx(0, 0, 1);
    let base_q = base_sol.bilateral_qty[ti];
    let mut quota_shock = base.clone();
    quota_shock.quotas.push(BilateralQuota {
        origin: 0,
        dest: 1,
        sector: 0,
        max_qty: 0.75 * base_q,
        importer_rent_share: 0.5, // Split rent 50/50 between importer and exporter
    });
    let quota_sol = solve_equilibrium(&model, &quota_shock, &cfg, Some(&base_sol)).expect("quota");
    assert!(
        (quota_sol.bilateral_qty[ti] - 0.75 * base_q).abs() < 1e-8,
        "binding quota not enforced: {} vs {}",
        quota_sol.bilateral_qty[ti],
        0.75 * base_q
    );
    assert!(
        quota_sol.quota_rents[0] > 1e-4,
        "binding quota must have positive rent"
    );
    assert!(quota_sol.quota_revenue[0] > 0.0 && quota_sol.quota_revenue[1] > 0.0);
    assert!(quota_sol.walras_residual.abs() < 1e-9);

    // Non-binding quota (150% of benchmark) must produce exact zero rent
    let mut slack_q = base.clone();
    slack_q.quotas.push(BilateralQuota {
        origin: 0,
        dest: 1,
        sector: 0,
        max_qty: 1.50 * base_q,
        importer_rent_share: 1.0,
    });
    let slack_sol = solve_equilibrium(&model, &slack_q, &cfg, Some(&base_sol)).expect("slack q");
    assert!(slack_sol.quota_rents[0].abs() < 1e-10);

    // 3. Binding minimum real wage floor in region 0: w_0 >= 1.05 * CPI_0
    let mut wf_shock = base.clone();
    wf_shock.real_wage_floor[0] = 1.05;
    let wf_sol = solve_equilibrium(&model, &wf_shock, &cfg, Some(&base_sol)).expect("wage floor");
    assert!(
        wf_sol.unemployment[0] > 1.0,
        "binding wage floor must induce unemployment"
    );
    assert!(
        (wf_sol.wage[0] - 1.05 * wf_sol.cpi[0]).abs() < 1e-9,
        "binding real wage floor complementarity failed"
    );
    assert!(wf_sol.walras_residual.abs() < 1e-9);
}

#[test]
fn test_gdyn_recursive_dynamic_accumulation_and_equity_accounting() {
    let model = CalibratedModel::from_sam(preset_gtap_3x3().expect("gtap3x3")).expect("cal");
    let cfg = McpConfig::default();
    let dyn_cfg = DynamicConfig::default_for(&model, 8);

    let mut policy = PolicyShock::baseline(&model);
    policy.tariffs.fill(0.0);

    let comp = run_dynamic_counterfactual(&model, &policy, &dyn_cfg, &cfg).expect("gdyn");
    assert_eq!(comp.bau.periods.len(), 8);
    assert_eq!(comp.policy.periods.len(), 8);

    // Verify exact stock identities in every period
    for t in 0..8 {
        let st = &comp.policy.periods[t];
        // Global NFI sums to zero identically
        let nfi_sum = neumaier_sum(&st.net_foreign_income);
        assert!(nfi_sum.abs() < 1e-11, "period {t} NFI sum = {nfi_sum}");

        // Domestic + Foreign capital == Total capital stock
        for r in 0..3 {
            let k_sum = st.domestic_capital_owned[r] + st.foreign_capital_owned[r];
            assert!(
                (k_sum - st.capital_stock[r]).abs() < 1e-10,
                "period {t} reg {r} equity mismatch"
            );
        }

        // Exact transition law K_{t+1} == (1 - delta) K_t + I_t
        if t + 1 < 8 {
            let next = &comp.policy.periods[t + 1];
            for r in 0..3 {
                let expected_k = (1.0 - model.sam.depreciation[r]) * st.capital_stock[r]
                    + st.solution.real_investment[r];
                assert!(
                    (next.capital_stock[r] - expected_k).abs() < 1e-10,
                    "capital accumulation mismatch at period {t} reg {r}"
                );
            }
        }
    }

    // Trade liberalization raises cumulative global welfare and stimulates capital accumulation
    let global_cum_ev: f64 = comp.cumulative_discounted_ev.iter().sum();
    let avg_dk: f64 = comp.final_capital_pct_diff.iter().sum::<f64>() / 3.0;
    assert!(
        global_cum_ev > 0.0,
        "dynamic global EV should be > 0, got {global_cum_ev}"
    );
    assert!(
        avg_dk > 0.0,
        "tariff elimination should induce positive capital accumulation, got {avg_dk}%"
    );
}

#[test]
fn test_har_and_sl4_binary_roundtrip_and_corruption_guard() {
    let sam = preset_gtap_3x3().expect("gtap3x3");
    let har = HarFile::from_sam(&sam);
    let bytes = har.to_bytes().expect("har encode");
    let decoded = HarFile::from_bytes(&bytes).expect("har decode");
    assert_eq!(har, decoded);

    // Check specific GTAP header contents
    let vfob = decoded.get("VFOB").expect("VFOB header");
    assert_eq!(vfob.dims, vec![3, 3, 3]);
    assert!(matches!(vfob.data, HarData::Real64(ref v) if v.len() == 27));

    // Truncated HAR must return FormatError
    let truncated = &bytes[..bytes.len() / 2];
    assert!(matches!(
        HarFile::from_bytes(truncated),
        Err(CgeError::FormatError { format: "HAR", .. })
    ));

    // SL4 roundtrip
    let model = CalibratedModel::from_sam(sam).expect("cal");
    let cfg = McpConfig::default();
    let base = PolicyShock::baseline(&model);
    let mut cf = base.clone();
    for t in &mut cf.tariffs {
        *t *= 0.5;
    }
    let s0 = solve_equilibrium(&model, &base, &cfg, None).expect("s0");
    let s1 = solve_equilibrium(&model, &cf, &cfg, Some(&s0)).expect("s1");
    let sl4 = Sl4Archive::from_solutions(&model, &s0, &s1);
    let sl4_bytes = sl4.to_bytes().expect("sl4 encode");
    let sl4_dec = Sl4Archive::from_bytes(&sl4_bytes).expect("sl4 decode");
    assert_eq!(sl4, sl4_dec);
}

#[test]
fn test_scalable_6x5_mixed_melitz_cge_solve() {
    let regs: Vec<String> = (0..6).map(|i| format!("R{i}")).collect();
    let secs: Vec<String> = (0..5).map(|i| format!("S{i}")).collect();
    let structs = vec![
        SectorStructure::Melitz {
            sigma: 3.8,
            pareto_k: 4.582,
        },
        SectorStructure::Melitz {
            sigma: 4.2,
            pareto_k: 5.1,
        },
        SectorStructure::Armington {
            sigma_d: 2.5,
            sigma_m: 5.0,
            cet_omega: Some(2.5),
        },
        SectorStructure::Armington {
            sigma_d: 3.0,
            sigma_m: 6.0,
            cet_omega: None,
        },
        SectorStructure::Armington {
            sigma_d: 2.0,
            sigma_m: 4.0,
            cet_omega: None,
        },
    ];
    let sam = build_balanced_sam("GTAP-6x5", regs, secs, structs, 0.10, 9999).expect("sam");
    let model = CalibratedModel::from_sam(sam).expect("cal");
    let cfg = McpConfig::default();
    let base = PolicyShock::baseline(&model);
    let mut cf = base.clone();
    for t in &mut cf.tariffs {
        *t *= 0.5;
    }

    let s0 = solve_equilibrium(&model, &base, &cfg, None).expect("6x5 base");
    let s1 = solve_equilibrium(&model, &cf, &cfg, Some(&s0)).expect("6x5 cf");
    assert!(s0.walras_residual.abs() < 1e-9);
    assert!(s1.walras_residual.abs() < 1e-9);
    assert!(s1.mcp.residual_inf < 1e-10);
}
