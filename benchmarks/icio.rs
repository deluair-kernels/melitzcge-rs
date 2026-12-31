//! In-process timings. The harness prepares identical binary matrices for all engines.
#![forbid(unsafe_code)]
use melitzcge_core::{
    CalibratedModel, McpConfig, PolicyShock, SamDataset, capacity::capacity_sweeps,
    solve_equilibrium,
};
use std::{
    hint::black_box,
    io::{Read, Write},
    time::Instant,
};

const N: usize = 36;
const B: usize = 24;
const BLOCKS: usize = 4 * N * N / B;
const WORKERS: usize = 12;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sam = SamDataset::from_icio_dir("data".as_ref(), 0.25)?;
    let model = CalibratedModel::from_sam(sam)?;
    let mut policy = PolicyShock::baseline(&model);
    for (i, t) in policy.tariffs.iter_mut().enumerate() {
        if i / 6 % 6 != i % 6 {
            *t += 0.05;
        }
    }
    let cfg = McpConfig {
        tolerance: 1e-12,
        ..Default::default()
    };
    let mut input = Vec::new();
    std::io::stdin().read_to_end(&mut input)?;
    let mut values = input
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&v| f64::from_le_bytes(v));
    let mut a = [[0.; N]; N];
    let mut f = vec![[[0.; B]; N]; BLOCKS];
    let mut cap = f.clone();
    let mut x = f.clone();
    for slot in a
        .iter_mut()
        .flatten()
        .chain(f.iter_mut().flatten().flatten())
        .chain(cap.iter_mut().flatten().flatten())
    {
        *slot = values.next().ok_or("short matrix")?;
    }
    let mut times = Vec::new();
    let mut cge = Vec::new();
    let mut solution = Vec::new();
    for _ in 0..10 {
        x.fill([[0.; B]; N]);
        let start = Instant::now();
        std::thread::scope(|scope| {
            for ((out, fd), limits) in x
                .chunks_mut(BLOCKS / WORKERS)
                .zip(f.chunks(BLOCKS / WORKERS))
                .zip(cap.chunks(BLOCKS / WORKERS))
            {
                let a = &a;
                scope.spawn(move || capacity_sweeps(a, fd, limits, out, 32));
            }
        });
        black_box(&x);
        times.push(start.elapsed().as_secs_f64() * 1000.);
    }
    for _ in 0..10 {
        let start = Instant::now();
        let sol = solve_equilibrium(&model, &policy, &cfg, None)?;
        cge.push(start.elapsed().as_secs_f64() * 1000.);
        solution = black_box(sol.mcp.x);
    }
    eprintln!(
        "{}",
        serde_json::json!({"capacity":&times[1..],"cge":&cge[1..],"state":solution})
    );
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for v in x.iter().flatten().flatten() {
        out.write_all(&v.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}
