//! `melitzcge` CLI frontend for `melitzcge-core`.
//!
//! Subcommands:
//! - `solve-static`   : Run static Armington/Melitz CGE counterfactual with tariff, CBAM, quota, or wage-floor shocks + Huff-Hertel EV decomposition.
//! - `solve-dynamic`  : Run GDyn-style multi-period recursive dynamic BAU vs counterfactual trajectory.
//! - `mcp-demo`       : Solve canonical nonlinear Mixed Complementarity Problem benchmarks (Kojima-Josephy).
//! - `har-export`     : Export a calibrated SAM preset to a GEMPACK `.har` binary archive.
//! - `har-inspect`    : Inspect headers, dimensions, and summaries of a `.har` or `.sl4` binary file.
//! - `bench`          : Run timed Rust performance benchmarks (MCP, static Melitz CGE, GDyn 10-period, scalable 6x5 CGE) and print JSON.

#![forbid(unsafe_code)]

use std::env;
use std::path::Path;
use std::process;
use std::time::Instant;

use melitzcge_core::{
    BilateralQuota, CalibratedModel, DynamicConfig, HarData, HarFile, McpConfig, PolicyShock,
    SectorStructure, Sl4Archive, build_balanced_sam, decompose_welfare, preset_bhr_2x2,
    preset_gtap_3x3, run_dynamic_counterfactual, solve_equilibrium, solve_mcp,
    solve_mcp_with_jacobian,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || args[1] == "--help" || args[1] == "-h" {
        print_usage();
        return;
    }

    if let Err(message) = validate_options(&args[1], &args[2..]) {
        eprintln!("error: {message}");
        process::exit(2);
    }
    let result = match args[1].as_str() {
        "sam-export" => {
            load_model(&args[2..]).map(|m| println!("{}", melitzcge_core::sam_to_json(&m.sam)))
        }
        "solve-static" => cmd_solve_static(&args[2..]),
        "solve-dynamic" => cmd_solve_dynamic(&args[2..]),
        "mcp-demo" => cmd_mcp_demo(&args[2..]),
        "har-export" => cmd_har_export(&args[2..]),
        "sl4-read" => cmd_sl4_read(&args[2..]),
        "har-inspect" => cmd_har_inspect(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        other => {
            eprintln!("error: unknown subcommand `{other}`");
            print_usage();
            process::exit(2);
        }
    };

    if let Err(err) = result {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

fn print_usage() {
    println!(
        "melitzcge 0.1.0, Pure-Rust Melitz Heterogeneous-Firm & Dynamic Recursive CGE Engine\n\
         \n\
         Model: --icio DIR [--investment-share F] | --sam FILE.json | --preset NAME\n\
         Policy: --import-tariff F adds an ad valorem rate on every foreign link\n\
         USAGE:\n\
           melitzcge sam-export    [model options]\n\
           melitzcge solve-static  [--preset gtap3x3|bhr-melitz|bhr-armington] [--tariff-scale F] [--cbam-eu P] [--quota Q] [--wage-floor F] [--sl4-out PATH] [--json]\n\
           melitzcge solve-dynamic [--preset gtap3x3|bhr-melitz|bhr-armington] [--periods T] [--tariff-scale F] [--cbam-eu P] [--json]\n\
           melitzcge mcp-demo      [--json]\n\
           melitzcge har-export    [--preset gtap3x3|bhr-melitz] --out PATH\n\
           melitzcge sl4-read      --path PATH\n\
           melitzcge har-inspect   --path PATH\n\
           melitzcge bench         [--iters N] [--json]"
    );
}

fn validate_options(cmd: &str, args: &[String]) -> Result<(), String> {
    let mut seen = std::collections::HashSet::new();
    let mut iter = args.iter();
    while let Some(flag) = iter.next() {
        let valid = match flag.as_str() {
            "--preset" | "--icio" | "--sam" | "--investment-share" => matches!(
                cmd,
                "solve-static" | "solve-dynamic" | "har-export" | "sam-export"
            ),
            "--tariff-scale" | "--cbam-eu" | "--import-tariff" => {
                matches!(cmd, "solve-static" | "solve-dynamic")
            }
            "--wage-floor" | "--quota" | "--sl4-out" => cmd == "solve-static",
            "--periods" => cmd == "solve-dynamic",
            "--json" => matches!(cmd, "solve-static" | "solve-dynamic" | "mcp-demo" | "bench"),
            "--iters" => cmd == "bench",
            "--out" => cmd == "har-export",
            "--path" => matches!(cmd, "har-inspect" | "sl4-read"),
            _ => false,
        };
        if !valid || !seen.insert(flag) {
            return Err(format!("unsupported or repeated option {flag}"));
        }
        if flag != "--json" && iter.next().is_none_or(|v| v.starts_with("--")) {
            return Err(format!("missing value for {flag}"));
        }
    }
    if has_flag(args, "--investment-share") && !has_flag(args, "--icio") {
        return Err("--investment-share requires --icio".into());
    }
    Ok(())
}

fn parse_flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return Some(args[i + 1].as_str());
        }
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn load_preset(name: &str) -> Result<CalibratedModel, String> {
    let sam = match name {
        "gtap3x3" => preset_gtap_3x3().map_err(|e| e.to_string())?,
        "bhr-melitz" => preset_bhr_2x2(true).map_err(|e| e.to_string())?,
        "bhr-armington" => preset_bhr_2x2(false).map_err(|e| e.to_string())?,
        other => {
            return Err(format!(
                "unknown preset `{other}` (expected gtap3x3, bhr-melitz, or bhr-armington)"
            ));
        }
    };
    CalibratedModel::from_sam(sam).map_err(|e| e.to_string())
}

fn load_model(args: &[String]) -> Result<CalibratedModel, String> {
    if ["--sam", "--icio", "--preset"]
        .iter()
        .filter(|flag| has_flag(args, flag))
        .count()
        > 1
    {
        return Err("choose one model source".into());
    }
    let sam = if let Some(dir) = parse_flag_value(args, "--icio") {
        let share = parse_flag_value(args, "--investment-share")
            .unwrap_or("0.25")
            .parse()
            .map_err(|_| "invalid investment share")?;
        melitzcge_core::SamDataset::from_icio_dir(Path::new(dir), share)
    } else if let Some(path) = parse_flag_value(args, "--sam") {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        melitzcge_core::SamDataset::from_json(&bytes)
    } else {
        return load_preset(parse_flag_value(args, "--preset").unwrap_or("gtap3x3"));
    }
    .map_err(|e| e.to_string())?;
    CalibratedModel::from_sam(sam).map_err(|e| e.to_string())
}

fn set_trade_policy(
    args: &[String],
    model: &CalibratedModel,
    policy: &mut PolicyShock,
    scale: f64,
    cbam: f64,
) -> Result<(), String> {
    let rate: f64 = parse_flag_value(args, "--import-tariff")
        .unwrap_or("0")
        .parse()
        .map_err(|_| "invalid tariff")?;
    if !rate.is_finite() || !scale.is_finite() {
        return Err("nonfinite tariff input".into());
    }
    if !cbam.is_finite() || cbam < 0. {
        return Err("invalid CBAM price".into());
    }
    let nr = model.sam.n_regions();
    for (i, t) in policy.tariffs.iter_mut().enumerate() {
        *t *= scale;
        if i / nr % nr != i % nr {
            *t += rate;
        }
    }
    if cbam > 0. {
        let eu = model
            .sam
            .regions
            .iter()
            .position(|r| r == "EU" || r == "EUR")
            .ok_or("no EU region")?;
        if model.sam.co2_intensity.iter().all(|&v| v == 0.) {
            return Err("SAM has no emissions intensities".into());
        }
        policy.carbon_price[eu] = cbam;
    }
    Ok(())
}

fn cmd_solve_static(args: &[String]) -> Result<(), String> {
    let tariff_scale: f64 = parse_flag_value(args, "--tariff-scale")
        .unwrap_or("0.0")
        .parse()
        .map_err(|_| "invalid --tariff-scale float".to_string())?;
    let cbam_eu: f64 = parse_flag_value(args, "--cbam-eu")
        .unwrap_or("0.0")
        .parse()
        .map_err(|_| "invalid --cbam-eu float".to_string())?;
    let quota_max: Option<f64> = match parse_flag_value(args, "--quota") {
        Some(v) => Some(v.parse().map_err(|_| "invalid --quota float".to_string())?),
        None => None,
    };
    let wage_floor: f64 = parse_flag_value(args, "--wage-floor")
        .unwrap_or("0.0")
        .parse()
        .map_err(|_| "invalid --wage-floor float".to_string())?;
    let sl4_out = parse_flag_value(args, "--sl4-out");
    let json_mode = has_flag(args, "--json");

    let model = load_model(args)?;
    let mcp_cfg = McpConfig {
        tolerance: 1e-12,
        ..Default::default()
    };

    let base_shock = PolicyShock::baseline(&model);
    let base_sol = solve_equilibrium(&model, &base_shock, &mcp_cfg, None)
        .map_err(|e| format!("baseline solve failed: {e}"))?;

    let mut cf_shock = base_shock.clone();
    set_trade_policy(args, &model, &mut cf_shock, tariff_scale, cbam_eu)?;
    if let Some(qmax) = quota_max {
        cf_shock.quotas.push(BilateralQuota {
            origin: 0,
            dest: 1,
            sector: 0,
            max_qty: qmax,
            importer_rent_share: 1.0,
        });
    }
    if wage_floor < 0.0 || !wage_floor.is_finite() {
        return Err("invalid wage floor".into());
    }
    if wage_floor > 0.0 {
        cf_shock.real_wage_floor[0] = wage_floor;
    }

    let t0 = Instant::now();
    let cf_sol = solve_equilibrium(&model, &cf_shock, &mcp_cfg, Some(&base_sol))
        .map_err(|e| format!("counterfactual solve failed: {e}"))?;
    let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let decomp = decompose_welfare(
        &model,
        &base_shock,
        &cf_shock,
        &base_sol,
        &cf_sol,
        8,
        &mcp_cfg,
    )
    .map_err(|e| format!("welfare decomposition failed: {e}"))?;

    if let Some(path_str) = sl4_out {
        let sl4 = Sl4Archive::from_solutions(&model, &base_sol, &cf_sol);
        let bytes = sl4.to_bytes().map_err(|e| e.to_string())?;
        std::fs::write(Path::new(path_str), bytes).map_err(|e| e.to_string())?;
    }

    if json_mode {
        let regions:Vec<_>=decomp.regions.iter().enumerate().map(|(i,reg)|serde_json::json!({
            "region":reg.region,"total_ev":reg.total_ev,"ev_pct":reg.ev_pct_consumption,
            "allocative":reg.allocative_efficiency,"tot":reg.terms_of_trade,
            "endowment":reg.endowment_capital,"melitz_variety":reg.melitz_variety,
            "melitz_selection":reg.melitz_selection,"savings_nfi":reg.savings_nfi_reconcile,
            "substitution":reg.substitution,"accounting_error":reg.component_sum()-reg.total_ev,
            "wage":cf_sol.wage[i],"rental":cf_sol.rental[i],"cpi":cf_sol.cpi[i],
            "unemployment":cf_sol.unemployment[i]
        })).collect();
        println!(
            "{}",
            serde_json::json!({
                "preset":model.sam.name,"tariff_scale":tariff_scale,"cbam_eu":cbam_eu,
                "import_tariff":parse_flag_value(args,"--import-tariff").unwrap_or("0").parse::<f64>().map_err(|_|"invalid tariff")?,
                "solve_ms":solve_ms,"mcp_iterations":cf_sol.mcp.iterations,
                "mcp_residual_inf":cf_sol.mcp.residual_inf,"walras_residual":cf_sol.walras_residual,
                "global_ev":decomp.global_total_ev,"global_allocative":decomp.global_allocative,
                "global_tot":decomp.global_terms_of_trade,"global_melitz_variety":decomp.global_melitz_variety,
                "global_melitz_selection":decomp.global_melitz_selection,"regions":regions,
                "quota_rents":cf_sol.quota_rents,"quota_quantities":cf_shock.quotas.iter().map(|q|cf_sol.bilateral_qty[model.sam.trade_idx(q.sector,q.origin,q.dest)]).collect::<Vec<_>>()
            })
        );
    } else {
        println!(
            "Static CGE Counterfactual: {} (tariff_scale={:.2}, cbam_eu={:.2})",
            model.sam.name, tariff_scale, cbam_eu
        );
        println!(
            "  MCP converged in {} iters | ||Phi||_inf = {:.3e} | Walras residual = {:.3e} | {:.3} ms",
            cf_sol.mcp.iterations, cf_sol.mcp.residual_inf, cf_sol.walras_residual, solve_ms
        );
        println!(
            "{:<8} {:>10} {:>8} {:>10} {:>10} {:>10} {:>10}",
            "Region", "Total EV", "EV %C", "Alloc", "ToT", "Variety", "Selection"
        );
        for reg in &decomp.regions {
            println!(
                "{:<8} {:>10.4} {:>7.3}% {:>10.4} {:>10.4} {:>10.4} {:>10.4}",
                reg.region,
                reg.total_ev,
                reg.ev_pct_consumption,
                reg.allocative_efficiency,
                reg.terms_of_trade,
                reg.melitz_variety,
                reg.melitz_selection
            );
        }
        println!(
            "{:<8} {:>10.4} {:>8} {:>10.4} {:>10.4} {:>10.4} {:>10.4}",
            "GLOBAL",
            decomp.global_total_ev,
            "",
            decomp.global_allocative,
            decomp.global_terms_of_trade,
            decomp.global_melitz_variety,
            decomp.global_melitz_selection
        );
    }

    Ok(())
}

fn cmd_solve_dynamic(args: &[String]) -> Result<(), String> {
    let periods: usize = parse_flag_value(args, "--periods")
        .unwrap_or("10")
        .parse()
        .map_err(|_| "invalid --periods integer".to_string())?;
    let tariff_scale: f64 = parse_flag_value(args, "--tariff-scale")
        .unwrap_or("0.0")
        .parse()
        .map_err(|_| "invalid --tariff-scale float".to_string())?;
    let cbam_eu: f64 = parse_flag_value(args, "--cbam-eu")
        .unwrap_or("0.0")
        .parse()
        .map_err(|_| "invalid --cbam-eu float".to_string())?;
    let json_mode = has_flag(args, "--json");

    let model = load_model(args)?;
    let mcp_cfg = McpConfig {
        tolerance: 1e-12,
        ..Default::default()
    };
    let dyn_cfg = DynamicConfig::default_for(&model, periods);

    let mut policy = PolicyShock::baseline(&model);
    set_trade_policy(args, &model, &mut policy, tariff_scale, cbam_eu)?;

    let t0 = Instant::now();
    let comp = run_dynamic_counterfactual(&model, &policy, &dyn_cfg, &mcp_cfg)
        .map_err(|e| format!("dynamic solve failed: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if json_mode {
        println!("{{");
        println!("  \"preset\": {},", serde_json::json!(model.sam.name));
        println!("  \"periods\": {periods},");
        println!("  \"elapsed_ms\": {elapsed_ms:.4},");
        println!("  \"regions\": [");
        for (r, name) in model.sam.regions.iter().enumerate() {
            let comma = if r + 1 < model.sam.n_regions() {
                ","
            } else {
                ""
            };
            println!(
                "    {{\"region\": {}, \"cum_discounted_ev\": {:.6}, \"final_capital_pct_diff\": {:.6}, \"final_utility_pct_diff\": {:.6}}}{comma}",
                serde_json::json!(name),
                comp.cumulative_discounted_ev[r],
                comp.final_capital_pct_diff[r],
                comp.final_utility_pct_diff[r]
            );
        }
        println!("  ]");
        println!("}}");
    } else {
        println!(
            "GDyn Recursive Dynamic Simulation ({}, T={} periods, {:.3} ms):",
            model.sam.name, periods, elapsed_ms
        );
        println!(
            "{:<8} {:>16} {:>14} {:>14}",
            "Region", "Cumul. Disc EV", "Final dK (%)", "Final dU (%)"
        );
        for (r, name) in model.sam.regions.iter().enumerate() {
            println!(
                "{:<8} {:>16.4} {:>13.4}% {:>13.4}%",
                name,
                comp.cumulative_discounted_ev[r],
                comp.final_capital_pct_diff[r],
                comp.final_utility_pct_diff[r]
            );
        }
    }
    Ok(())
}

fn cmd_mcp_demo(args: &[String]) -> Result<(), String> {
    let json_mode = has_flag(args, "--json");
    // Canonical Kojima-Josephy (1979) 4D nonlinear complementarity problem
    // Exact solution: x* = (sqrt(6)/2, 0, 0, 0.5)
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
    let x0 = [1.0, 1.0, 1.0, 1.0];
    let lower = [0.0; 4];
    let upper = [f64::INFINITY; 4];
    let cfg = McpConfig {
        tolerance: 1e-12,
        ..McpConfig::default()
    };

    let t0 = Instant::now();
    let sol =
        solve_mcp_with_jacobian(&x0, &lower, &upper, &cfg, f, jac).map_err(|e| e.to_string())?;
    let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;

    if json_mode {
        println!(
            "{{\"problem\": \"Kojima-Josephy-4D\", \"x\": [{:.12}, {:.12}, {:.12}, {:.12}], \"residual_inf\": {:.3e}, \"iterations\": {}, \"elapsed_us\": {:.3}}}",
            sol.x[0], sol.x[1], sol.x[2], sol.x[3], sol.residual_inf, sol.iterations, elapsed_us
        );
    } else {
        println!("Kojima-Josephy 4D Nonlinear MCP (PATH benchmark):");
        println!(
            "  x* = [{:.10}, {:.10}, {:.10}, {:.10}]",
            sol.x[0], sol.x[1], sol.x[2], sol.x[3]
        );
        println!(
            "  ||Phi||_inf = {:.3e} | iters = {} | {:.2} us",
            sol.residual_inf, sol.iterations, elapsed_us
        );
    }
    Ok(())
}

fn cmd_har_export(args: &[String]) -> Result<(), String> {
    let out_path =
        parse_flag_value(args, "--out").ok_or_else(|| "missing required --out PATH".to_string())?;
    let model = load_model(args)?;
    let har = HarFile::from_sam(&model.sam);
    std::fs::write(out_path, har.to_gempack().map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    println!(
        "Exported {} ({} headers) to {}",
        model.sam.name,
        har.headers.len(),
        out_path
    );
    Ok(())
}

fn cmd_sl4_read(args: &[String]) -> Result<(), String> {
    let bytes = std::fs::read(parse_flag_value(args, "--path").ok_or("missing --path")?)
        .map_err(|e| e.to_string())?;
    let values = HarFile::from_gempack(&bytes)
        .and_then(|file| file.sl4_cumulative())
        .map_err(|e| e.to_string())?;
    println!("{}", serde_json::json!(values));
    Ok(())
}

fn cmd_har_inspect(args: &[String]) -> Result<(), String> {
    let path_str = parse_flag_value(args, "--path")
        .ok_or_else(|| "missing required --path PATH".to_string())?;
    let bytes = std::fs::read(path_str).map_err(|e| e.to_string())?;
    let har = HarFile::from_gempack(&bytes)
        .or_else(|_| HarFile::from_bytes(&bytes))
        .map_err(|e| e.to_string())?;
    println!("HAR Archive `{path_str}` ({} headers):", har.headers.len());
    for h in &har.headers {
        let dtype = match &h.data {
            HarData::CharSet { items, .. } => format!("1C (n={})", items.len()),
            HarData::Real32(v) => format!("f32 (n={})", v.len()),
            HarData::Real64(v) => format!("f64 (n={})", v.len()),
            HarData::Int32(v) => format!("2I (n={})", v.len()),
        };
        println!(
            "  {:<4} | {:<14} | dims={:?} | {}",
            h.name_str(),
            dtype,
            h.dims,
            h.description
        );
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let iters: usize = parse_flag_value(args, "--iters")
        .unwrap_or("25")
        .parse()
        .map_err(|_| "invalid --iters integer".to_string())?;
    let mcp_cfg = McpConfig {
        tolerance: 1e-10,
        ..McpConfig::default()
    };

    // Benchmark 1: Kojima-Josephy 4D MCP (1000 solves for high-resolution timing)
    if iters == 0 {
        return Err("iters must be positive".into());
    }
    let kj_iters = (iters * 40).max(200);
    let kj_f = |x: &[f64]| {
        Ok(vec![
            3.0 * x[0] * x[0] + 2.0 * x[0] * x[1] + 2.0 * x[1] * x[1] + x[2] + 3.0 * x[3] - 6.0,
            2.0 * x[0] * x[0] + x[0] + x[1] * x[1] + 10.0 * x[2] + 2.0 * x[3] - 2.0,
            3.0 * x[0] * x[0] + x[0] * x[1] + 2.0 * x[1] * x[1] + 2.0 * x[2] + 9.0 * x[3] - 9.0,
            x[0] * x[0] + 3.0 * x[1] * x[1] + 2.0 * x[2] + 3.0 * x[3] - 3.0,
        ])
    };
    let kj_j = |x: &[f64]| {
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
    let mut kj_times_us = Vec::with_capacity(kj_iters);
    let mut kj_res = 0.0_f64;
    for _ in 0..kj_iters {
        let t0 = Instant::now();
        let sol = solve_mcp_with_jacobian(
            &[1.0, 1.0, 1.0, 1.0],
            &[0.0; 4],
            &[f64::INFINITY; 4],
            &mcp_cfg,
            kj_f,
            kj_j,
        )
        .map_err(|e| e.to_string())?;
        kj_times_us.push(t0.elapsed().as_secs_f64() * 1e6);
        kj_res = sol.residual_inf;
    }

    // Benchmark 2: BHR 2x2 Melitz Static CGE tariff elimination
    let bhr_model = load_preset("bhr-melitz")?;
    let bhr_base = PolicyShock::baseline(&bhr_model);
    let mut bhr_cf = bhr_base.clone();
    bhr_cf.tariffs.fill(0.0);
    let mut bhr_times_ms = Vec::with_capacity(iters);
    let mut bhr_ev_sum = 0.0_f64;
    let mut bhr_walras = 0.0_f64;
    let bhr_base_sol =
        solve_equilibrium(&bhr_model, &bhr_base, &mcp_cfg, None).map_err(|e| e.to_string())?;
    for _ in 0..iters {
        let t0 = Instant::now();
        let sol = solve_equilibrium(&bhr_model, &bhr_cf, &mcp_cfg, Some(&bhr_base_sol))
            .map_err(|e| e.to_string())?;
        bhr_times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        bhr_ev_sum = bhr_base_sol
            .cpi
            .iter()
            .zip(bhr_base_sol.utility.iter())
            .zip(sol.utility.iter())
            .map(|((&c, &u0), &u1)| c * (u1 - u0))
            .sum();
        bhr_walras = sol.walras_residual;
    }

    // Benchmark 3: GTAP-HET 3x3 Mixed (Armington+CET + Melitz) Static + CBAM
    let gtap3 = load_preset("gtap3x3")?;
    let g3_base = PolicyShock::baseline(&gtap3);
    let mut g3_cf = g3_base.clone();
    for t in &mut g3_cf.tariffs {
        *t *= 0.5;
    }
    g3_cf.carbon_price[1] = 80.0;
    let g3_base_sol =
        solve_equilibrium(&gtap3, &g3_base, &mcp_cfg, None).map_err(|e| e.to_string())?;
    let mut g3_times_ms = Vec::with_capacity(iters);
    let mut g3_walras = 0.0_f64;
    for _ in 0..iters {
        let t0 = Instant::now();
        let sol = solve_equilibrium(&gtap3, &g3_cf, &mcp_cfg, Some(&g3_base_sol))
            .map_err(|e| e.to_string())?;
        g3_times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        g3_walras = sol.walras_residual;
    }

    // Benchmark 4: GDyn 10-period Recursive Dynamic (BAU + Counterfactual = 20 CGE solves)
    let dyn_iters = (iters / 3).max(5);
    let dyn_cfg = DynamicConfig::default_for(&gtap3, 10);
    let mut gdyn_times_ms = Vec::with_capacity(dyn_iters);
    let mut gdyn_cum_ev = 0.0_f64;
    for _ in 0..dyn_iters {
        let t0 = Instant::now();
        let comp = run_dynamic_counterfactual(&gtap3, &g3_cf, &dyn_cfg, &mcp_cfg)
            .map_err(|e| e.to_string())?;
        gdyn_times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        gdyn_cum_ev = comp.cumulative_discounted_ev.iter().sum();
    }

    // Benchmark 5: Scaled 6x5 Mixed Melitz+Armington CGE (78+ nonlinear MCP variables)
    let regs6: Vec<String> = (0..6).map(|i| format!("R{i}")).collect();
    let secs5: Vec<String> = (0..5).map(|i| format!("S{i}")).collect();
    let structs5 = vec![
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
            cet_omega: None,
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
    let sam65 = build_balanced_sam("GTAP-6x5-Melitz", regs6, secs5, structs5, 0.10, 4242)
        .map_err(|e| e.to_string())?;
    let m65 = CalibratedModel::from_sam(sam65).map_err(|e| e.to_string())?;
    let s65_base = PolicyShock::baseline(&m65);
    let mut s65_cf = s65_base.clone();
    for t in &mut s65_cf.tariffs {
        *t *= 0.5;
    }
    let s65_base_sol =
        solve_equilibrium(&m65, &s65_base, &mcp_cfg, None).map_err(|e| e.to_string())?;
    let mut s65_times_ms = Vec::with_capacity(dyn_iters);
    let mut s65_walras = 0.0_f64;
    let mut s65_nvars = 0usize;
    for _ in 0..dyn_iters {
        let t0 = Instant::now();
        let sol = solve_equilibrium(&m65, &s65_cf, &mcp_cfg, Some(&s65_base_sol))
            .map_err(|e| e.to_string())?;
        s65_times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        s65_walras = sol.walras_residual;
        s65_nvars = sol.mcp.x.len();
    }

    // Benchmark 6: Large-scale 64D nonlinear LCP via FD MCP (comparable to C and Python)
    let lcp_n = 64usize;
    let lcp_iters = iters.max(10);
    let mut lcp_times_ms = Vec::with_capacity(lcp_iters);
    let mut lcp_res = 0.0_f64;
    let lcp_x0 = vec![0.5_f64; lcp_n];
    let lcp_lo = vec![0.0_f64; lcp_n];
    let lcp_hi = vec![f64::INFINITY; lcp_n];
    for _ in 0..lcp_iters {
        let t0 = Instant::now();
        let sol = solve_mcp(&lcp_x0, &lcp_lo, &lcp_hi, &mcp_cfg, |x| {
            let mut out = vec![0.0_f64; lcp_n];
            for i in 0..lcp_n {
                let mut v = 4.0 * x[i] + 0.1 * x[i] * x[i] * x[i];
                if i > 0 {
                    v -= x[i - 1];
                }
                if i + 1 < lcp_n {
                    v -= x[i + 1];
                }
                let q = if i % 2 == 0 { -1.5 } else { 0.8 };
                out[i] = v + q;
            }
            Ok(out)
        })
        .map_err(|e| e.to_string())?;
        lcp_times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        lcp_res = sol.residual_inf;
    }

    println!("{{");
    println!(
        "  \"kojima_josephy_4d_mcp_us\": {{\"median\": {:.4}, \"min\": {:.4}, \"iters\": {kj_iters}, \"residual_inf\": {:.3e}}},",
        median(&mut kj_times_us),
        min_val(&kj_times_us),
        kj_res
    );
    println!(
        "  \"nonlinear_mcp_64d_ms\": {{\"median\": {:.4}, \"min\": {:.4}, \"iters\": {lcp_iters}, \"residual_inf\": {:.3e}}},",
        median(&mut lcp_times_ms),
        min_val(&lcp_times_ms),
        lcp_res
    );
    println!(
        "  \"bhr_2x2_melitz_static_ms\": {{\"median\": {:.4}, \"min\": {:.4}, \"iters\": {iters}, \"global_ev\": {:.8}, \"walras_residual\": {:.3e}}},",
        median(&mut bhr_times_ms),
        min_val(&bhr_times_ms),
        bhr_ev_sum,
        bhr_walras
    );
    println!(
        "  \"gtap_3x3_melitz_cbam_ms\": {{\"median\": {:.4}, \"min\": {:.4}, \"iters\": {iters}, \"walras_residual\": {:.3e}}},",
        median(&mut g3_times_ms),
        min_val(&g3_times_ms),
        g3_walras
    );
    println!(
        "  \"gdyn_3x3_10period_ms\": {{\"median\": {:.4}, \"min\": {:.4}, \"iters\": {dyn_iters}, \"cum_discounted_ev\": {:.6}}},",
        median(&mut gdyn_times_ms),
        min_val(&gdyn_times_ms),
        gdyn_cum_ev
    );
    println!(
        "  \"gtap_6x5_melitz_static_ms\": {{\"median\": {:.4}, \"min\": {:.4}, \"iters\": {dyn_iters}, \"n_vars\": {s65_nvars}, \"walras_residual\": {:.3e}}}",
        median(&mut s65_times_ms),
        min_val(&s65_times_ms),
        s65_walras
    );
    println!("}}");
    Ok(())
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn min_val(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::INFINITY, f64::min)
}
