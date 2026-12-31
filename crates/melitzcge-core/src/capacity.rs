//! Capacity-constrained Leontief order propagation. Inputs and output are
//! scenario blocks, each row holding contiguous scenarios for a single activity.

/// Projected Gauss-Seidel sweeps on x - Ax - f, with diagonal terms already
/// divided out of A and f. The caller supplies nonnegative demand and ceilings,
/// zero diagonal, the starting iterate and the number of sweeps.
pub fn capacity_sweeps<const N: usize, const B: usize>(
    a: &[[f64; N]; N],
    demand: &[[[f64; B]; N]],
    capacity: &[[[f64; B]; N]],
    output: &mut [[[f64; B]; N]],
    sweeps: usize,
) {
    assert_eq!(demand.len(), output.len());
    assert_eq!(capacity.len(), output.len());
    for ((x, f), cap) in output.iter_mut().zip(demand).zip(capacity) {
        for _ in 0..sweeps {
            for i in 0..N {
                let mut orders = f[i];
                for (&coeff, source) in a[i].iter().zip(x.iter()) {
                    for (dst, &qty) in orders.iter_mut().zip(source) {
                        *dst = coeff.mul_add(qty, *dst);
                    }
                }
                for j in 0..B {
                    x[i][j] = if orders[j] < cap[i][j] {
                        orders[j]
                    } else {
                        cap[i][j]
                    };
                }
            }
        }
    }
}
