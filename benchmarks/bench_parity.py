"""Local ICIO benchmark and independent SciPy equilibrium checks."""

import csv
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import root

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_BIN = REPO_ROOT / "target" / "release" / "melitzcge"
C_SRC = REPO_ROOT / "benchmarks" / "bench_c.c"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"


# ---------------------------------------------------------------------------
# 1. Independent Python GEMPACK reader for the single-record ICIO export (Fortran sequential records)
# ---------------------------------------------------------------------------
def read_fortran_record(buf: bytes, cursor: int):
    (rec_len,) = struct.unpack_from("<I", buf, cursor)
    cursor += 4
    payload = buf[cursor : cursor + rec_len]
    cursor += rec_len
    (suffix,) = struct.unpack_from("<I", buf, cursor)
    cursor += 4
    assert suffix == rec_len, f"Fortran record mismatch: {rec_len} != {suffix}"
    return payload, cursor


def read_har_file(path: Path) -> dict:
    buf = path.read_bytes()
    cursor = 0
    headers = {}
    while cursor < len(buf):
        name_rec, cursor = read_fortran_record(buf, cursor)
        name = name_rec[:4].decode("ascii").strip()
        desc_rec, cursor = read_fortran_record(buf, cursor)
        type_code = desc_rec[4:6].decode("ascii")
        (ndims,) = struct.unpack_from("<i", desc_rec, 80)
        dims = list(struct.unpack_from(f"<{ndims}i", desc_rec, 84))
        data_rec, cursor = read_fortran_record(buf, cursor)

        assert data_rec[:4] == b"    " and len(dims) == 2
        if type_code == "1C":
            count, width = dims
            assert struct.unpack_from("<iii", data_rec, 4) == (1, count, count)
            headers[name] = [
                data_rec[16 + i * width : 16 + (i + 1) * width].decode("ascii").strip()
                for i in range(count)
            ]
        else:
            assert type_code == "2R"
            m, n = dims
            assert struct.unpack_from("<7i", data_rec, 4) == (1, m, n, 1, m, 1, n)
            headers[name] = np.frombuffer(data_rec, dtype="<f4", offset=32).reshape(
                dims, order="F"
            )
    return headers


# ---------------------------------------------------------------------------
# 2. Independent Python/NumPy/SciPy Fischer-Burmeister MCP Solvers
# ---------------------------------------------------------------------------
def fb_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.hypot(a, b) - a - b


def solve_kj_scipy():
    def phi(x):
        f = np.array(
            [
                3.0 * x[0] ** 2
                + 2.0 * x[0] * x[1]
                + 2.0 * x[1] ** 2
                + x[2]
                + 3.0 * x[3]
                - 6.0,
                2.0 * x[0] ** 2 + x[0] + x[1] ** 2 + 10.0 * x[2] + 2.0 * x[3] - 2.0,
                3.0 * x[0] ** 2
                + x[0] * x[1]
                + 2.0 * x[1] ** 2
                + 2.0 * x[2]
                + 9.0 * x[3]
                - 9.0,
                x[0] ** 2 + 3.0 * x[1] ** 2 + 2.0 * x[2] + 3.0 * x[3] - 3.0,
            ]
        )
        return fb_vec(x, f)

    sol = root(phi, np.ones(4), method="hybr", tol=1e-12)
    assert sol.success, f"KJ SciPy failed: {sol.message}"
    return sol.x, float(np.max(np.abs(sol.fun)))


class PyCgeModel:
    """Independent reference implementation of the exact calibrated Melitz + Armington + CET CGE."""

    def __init__(self, har: dict, structures: list, sigma_cons: float = 0.85):
        self.regions = har["REG"]
        self.sectors = har["COMM"]
        self.nr = len(self.regions)
        self.ns = len(self.sectors)
        self.structures = structures

        self.va_l = har["VLAB"]  # (R, S)
        self.va_k = har["VCAP"]  # (R, S)
        self.vint = har["VINT"]  # (R, S_in, S_out)
        self.vfob = har["VFOB"]  # (S, R_orig, R_dest)
        self.tms = har["TMS"]  # (S, R_orig, R_dest)
        self.cons = har["CONS"]  # (R, S)
        self.inv = har["INV"]  # (R, S)
        self.co2 = har["CO2I"]  # (R, S)
        self.sigma_va = har["ESUB"]  # (S,)
        self.sigma_cons = np.full(self.nr, sigma_cons)

        self.labor_endow = self.va_l.sum(axis=1)
        self.cap_endow = self.va_k.sum(axis=1)

        va = self.va_l + self.va_k
        int_col = self.vint.sum(axis=1)  # (R, S_out)
        self.y0 = va + int_col
        self.theta_va = va / self.y0
        self.theta_l = self.va_l / va
        self.theta_k = self.va_k / va
        self.a_io = self.vint / self.y0[:, None, :]

        c_tot = self.cons.sum(axis=1)
        i_tot = self.inv.sum(axis=1)
        self.beta_c = self.cons / c_tot[:, None]
        self.beta_i = self.inv / i_tot[:, None]

        tariff_rev = np.einsum("srd,srd->d", self.tms, self.vfob)
        self.base_inc = self.labor_endow + self.cap_endow + tariff_rev
        self.sav_rate = (self.base_inc - c_tot) / self.base_inc
        self.inv_shares = i_tot / i_tot.sum()

        # Trade calibrations
        self.base_bp = 1.0 + self.tms
        self.arm_dom = np.zeros((self.ns, self.nr))
        self.arm_imp = np.zeros((self.ns, self.nr, self.nr))
        self.cet_dom = np.zeros((self.ns, self.nr))
        self.melitz = [None] * self.ns

        for s in range(self.ns):
            buyer = self.vfob[s] * self.base_bp[s]
            for r in range(self.nr):
                row_s = self.vfob[s, r, :].sum()
                self.cet_dom[s, r] = self.vfob[s, r, r] / row_s
            for d in range(self.nr):
                dom_b = buyer[d, d]
                tot_b = buyer[:, d].sum()
                imp_b = tot_b - dom_b
                self.arm_dom[s, d] = dom_b / tot_b
                if imp_b > 1e-14:
                    for r in range(self.nr):
                        if r != d:
                            self.arm_imp[s, d, r] = buyer[r, d] / imp_b

            st = self.structures[s]
            if st["type"] == "melitz":
                sig = st["sigma"]
                k = st["pareto_k"]
                e_d = buyer.sum(axis=0)
                rev_r = self.vfob[s].sum(axis=1)
                f_e = ((sig - 1.0) / (k * sig)) * rev_r
                f_rd = np.zeros((self.nr, self.nr))
                tau_rd = np.zeros((self.nr, self.nr))
                for r in range(self.nr):
                    max_v = max(float(self.vfob[s, r].max()), 1e-12)
                    for d in range(self.nr):
                        v = self.vfob[s, r, d]
                        if v <= 1e-15:
                            continue
                        s_act0 = (
                            0.80
                            if r == d
                            else float(
                                np.clip(0.15 + 0.45 * np.sqrt(v / max_v), 0.05, 0.65)
                            )
                        )
                        phi0 = s_act0 ** (-1.0 / k)
                        f_rd[r, d] = ((k - sig + 1.0) * v) / (k * sig * s_act0)
                        tau_rd[r, d] = (
                            ((sig - 1.0) / sig)
                            * phi0
                            * (
                                e_d[d]
                                / (sig * f_rd[r, d] * (self.base_bp[s, r, d] ** sig))
                            )
                            ** (1.0 / (sig - 1.0))
                        )
                self.melitz[s] = {
                    "sigma": sig,
                    "k": k,
                    "f_e": f_e,
                    "f_rd": f_rd,
                    "tau_rd": tau_rd,
                }

    @staticmethod
    def _ces_p(shares, prices, base_p, sigma):
        rel = prices / base_p
        mask = shares > 0.0
        if abs(sigma - 1.0) < 1e-7:
            return float(np.exp(np.sum(shares[mask] * np.log(rel[mask]))))
        return float(
            np.sum(shares[mask] * (rel[mask] ** (1.0 - sigma))) ** (1.0 / (1.0 - sigma))
        )

    @staticmethod
    def _ces_q(shares, prices, base_p, sigma, q, p_comp):
        out = np.zeros_like(shares)
        mask = shares > 0.0
        rel = prices[mask] / base_p[mask]
        out[mask] = q * (shares[mask] / base_p[mask]) * ((p_comp / rel) ** sigma)
        return out

    def solve(self, tariffs: np.ndarray, carbon_price: np.ndarray):
        nr, ns = self.nr, self.ns
        mel_sectors = [s for s in range(ns) if self.structures[s]["type"] == "melitz"]
        cet_sectors = [
            s
            for s in range(ns)
            if self.structures[s]["type"] == "armington"
            and self.structures[s].get("cet_omega") is not None
        ]

        # Pack x0: w(R), rk(R), pcomp(R*S), yout(R*S), inc(R), m_entry(len(mel)*R), cet(len(cet)*2*R)
        x0 = np.concatenate(
            [
                np.ones(nr),
                np.ones(nr),
                np.ones(nr * ns),
                self.y0.ravel(),
                self.base_inc.copy(),
                np.ones(len(mel_sectors) * nr),
                np.ones(len(cet_sectors) * 2 * nr),
            ]
        )

        wedges = np.ones((ns, nr, nr))
        cbam_r = np.zeros((ns, nr, nr))
        for s in range(ns):
            for r in range(nr):
                for d in range(nr):
                    cb = (
                        max(0.0, carbon_price[d] - carbon_price[r]) * self.co2[r, s]
                        if r != d
                        else 0.0
                    )
                    cbam_r[s, r, d] = cb
                    wedges[s, r, d] = 1.0 + tariffs[s, r, d] + cb

        def eval_sys(x):
            pos = 0
            w = np.maximum(x[pos : pos + nr], 1e-6)
            pos += nr
            rk = np.maximum(x[pos : pos + nr], 1e-6)
            pos += nr
            p_comp = np.maximum(x[pos : pos + nr * ns], 1e-6).reshape(nr, ns)
            pos += nr * ns
            y_out = np.maximum(x[pos : pos + nr * ns], 1e-8).reshape(nr, ns)
            pos += nr * ns
            y_inc = np.maximum(x[pos : pos + nr], 1e-6)
            pos += nr
            m_entries = {}
            for s in mel_sectors:
                m_entries[s] = np.maximum(x[pos : pos + nr], 1e-8)
                pos += nr
            cet_prices = {}
            for s in cet_sectors:
                p_dom = np.maximum(x[pos : pos + nr], 1e-6)
                pos += nr
                p_exp = np.maximum(x[pos : pos + nr], 1e-6)
                pos += nr
                cet_prices[s] = (p_dom, p_exp)

            unit_cost = np.zeros((nr, ns))
            l_dem = np.zeros(nr)
            k_dem = np.zeros(nr)
            q_tot = np.zeros((nr, ns))

            for r in range(nr):
                for s in range(ns):
                    sh = np.array([self.theta_l[r, s], self.theta_k[r, s]])
                    pr = np.array([w[r], rk[r]])
                    p_va = self._ces_p(sh, pr, np.ones(2), self.sigma_va[s])
                    unit_cost[r, s] = self.theta_va[r, s] * p_va + np.dot(
                        self.a_io[r, :, s], p_comp[r]
                    )
                    q_tot[r, :] += self.a_io[r, :, s] * y_out[r, s]
                    fd = self._ces_q(
                        sh,
                        pr,
                        np.ones(2),
                        self.sigma_va[s],
                        self.theta_va[r, s] * y_out[r, s],
                        p_va,
                    )
                    l_dem[r] += fd[0]
                    k_dem[r] += fd[1]

            cpi = np.zeros(nr)
            p_inv = np.zeros(nr)
            c_exp = (1.0 - self.sav_rate) * y_inc
            sav = self.sav_rate * y_inc
            util = np.zeros(nr)
            for r in range(nr):
                cpi[r] = self._ces_p(
                    self.beta_c[r], p_comp[r], np.ones(ns), self.sigma_cons[r]
                )
                p_inv[r] = float(np.dot(self.beta_i[r], p_comp[r]))
                util[r] = c_exp[r] / cpi[r]

            g_sav = sav.sum()
            for r in range(nr):
                inv_q = (self.inv_shares[r] * g_sav) / p_inv[r]
                c_q = self._ces_q(
                    self.beta_c[r],
                    p_comp[r],
                    np.ones(ns),
                    self.sigma_cons[r],
                    util[r],
                    cpi[r],
                )
                q_tot[r] += c_q + self.beta_i[r] * inv_q

            res_p = np.zeros((nr, ns))
            res_y = np.zeros((nr, ns))
            res_mel = []
            res_cet = []
            tax_rev = np.zeros(nr)

            for s in range(ns):
                st = self.structures[s]
                if st["type"] == "armington":
                    omega = st.get("cet_omega")
                    if omega is not None:
                        p_dom, p_exp = cet_prices[s]
                    else:
                        p_dom = unit_cost[:, s]
                        p_exp = unit_cost[:, s]
                    dom_dem = np.zeros(nr)
                    exp_dem = np.zeros(nr)
                    for d in range(nr):
                        bp = np.array(
                            [
                                (p_dom[r] if r == d else p_exp[r]) * wedges[s, r, d]
                                for r in range(nr)
                            ]
                        )
                        imp_sh = self.arm_imp[s, d]
                        imp_top = max(0.0, 1.0 - self.arm_dom[s, d])
                        p_imp = (
                            self._ces_p(
                                imp_sh, bp, self.base_bp[s, :, d], st["sigma_m"]
                            )
                            if imp_top > 1e-14
                            else 1.0
                        )
                        top_sh = np.array([self.arm_dom[s, d], imp_top])
                        top_p = np.array([bp[d], p_imp])
                        top_b = np.array([self.base_bp[s, d, d], 1.0])
                        p_impl = self._ces_p(top_sh, top_p, top_b, st["sigma_d"])
                        res_p[d, s] = p_comp[d, s] - p_impl
                        tq = self._ces_q(
                            top_sh, top_p, top_b, st["sigma_d"], q_tot[d, s], p_impl
                        )
                        qb = np.zeros(nr)
                        qb[d] = tq[0]
                        if imp_top > 1e-14:
                            iq = self._ces_q(
                                imp_sh,
                                bp,
                                self.base_bp[s, :, d],
                                st["sigma_m"],
                                tq[1],
                                p_imp,
                            )
                            for r in range(nr):
                                if r != d:
                                    qb[r] = iq[r]
                        for r in range(nr):
                            pfob = p_dom[r] if r == d else p_exp[r]
                            if r == d:
                                dom_dem[r] += qb[r]
                            else:
                                exp_dem[r] += qb[r]
                            tax_rev[d] += (
                                (tariffs[s, r, d] + cbam_r[s, r, d]) * pfob * qb[r]
                            )

                    if omega is not None:
                        p_dom, p_exp = cet_prices[s]
                        rc_dom = np.zeros(nr)
                        rc_exp = np.zeros(nr)
                        for r in range(nr):
                            a_d = self.cet_dom[s, r]
                            a_e = max(0.0, 1.0 - a_d)
                            p_rev = (
                                a_d * (p_dom[r] ** (1.0 + omega))
                                + a_e * (p_exp[r] ** (1.0 + omega))
                            ) ** (1.0 / (1.0 + omega))
                            sup_d = y_out[r, s] * a_d * ((p_dom[r] / p_rev) ** omega)
                            sup_e = y_out[r, s] * a_e * ((p_exp[r] / p_rev) ** omega)
                            res_y[r, s] = p_rev - unit_cost[r, s]
                            rc_dom[r] = sup_d - dom_dem[r]
                            rc_exp[r] = sup_e - exp_dem[r]
                        res_cet.extend([rc_dom, rc_exp])
                    else:
                        res_y[:, s] = y_out[:, s] - (dom_dem + exp_dem)
                else:
                    mp = self.melitz[s]
                    sig = mp["sigma"]
                    k = mp["k"]
                    markup = sig / (sig - 1.0)
                    kappa = (k / (k - sig + 1.0)) ** (1.0 / (sig - 1.0))
                    m_vec = m_entries[s]
                    c_vec = unit_cost[:, s]
                    p_vec = p_comp[:, s]
                    e_vec = p_vec * q_tot[:, s]
                    p_acc = np.zeros(nr)
                    fe_res = np.zeros(nr)
                    for r in range(nr):
                        exp_pi = 0.0
                        in_dem = m_vec[r] * mp["f_e"][r]
                        for d in range(nr):
                            f_rd = mp["f_rd"][r, d]
                            if f_rd <= 0.0:
                                continue
                            t_rd = wedges[s, r, d]
                            tau_rd = mp["tau_rd"][r, d]
                            phi_raw = (
                                (
                                    (sig * c_vec[r] * f_rd / e_vec[d])
                                    ** (1.0 / (sig - 1.0))
                                )
                                * (t_rd**markup)
                                * (markup * c_vec[r] * tau_rd / p_vec[d])
                            )
                            phi_s = max(phi_raw, 1.0)
                            phi_t = kappa * phi_s
                            s_act = phi_s ** (-k)
                            n_rd = m_vec[r] * s_act
                            p_fob = markup * c_vec[r] * tau_rd / phi_t
                            p_buy = t_rd * p_fob
                            if phi_raw >= 1.0:
                                r_t = (k * sig / (k - sig + 1.0)) * c_vec[r] * f_rd
                                net_pi = (
                                    ((sig - 1.0) / (k - sig + 1.0)) * c_vec[r] * f_rd
                                )
                            else:
                                r_t = (
                                    (e_vec[d] / t_rd)
                                    * (p_vec[d] ** (sig - 1.0))
                                    * (p_buy ** (1.0 - sig))
                                )
                                net_pi = r_t / sig - c_vec[r] * f_rd
                            v_fob = n_rd * r_t
                            p_acc[d] += n_rd * (p_buy ** (1.0 - sig))
                            tax_rev[d] += (tariffs[s, r, d] + cbam_r[s, r, d]) * v_fob
                            exp_pi += s_act * net_pi
                            in_dem += ((sig - 1.0) / sig) * v_fob / c_vec[
                                r
                            ] + n_rd * f_rd
                        res_y[r, s] = y_out[r, s] - in_dem
                        fe_res[r] = c_vec[r] * mp["f_e"][r] - exp_pi
                    for d in range(nr):
                        res_p[d, s] = p_vec[d] - (p_acc[d] ** (1.0 / (1.0 - sig)))
                    res_mel.append(fe_res)

            res_inc = y_inc - (w * self.labor_endow + rk * self.cap_endow + tax_rev)
            res_w = self.labor_endow - l_dem
            res_k = self.cap_endow - k_dem
            res_k[0] = cpi[0] - 1.0

            parts = (
                [res_w, res_k, res_p.ravel(), res_y.ravel(), res_inc]
                + res_mel
                + res_cet
            )
            return np.concatenate(parts), {"w": w, "rk": rk, "cpi": cpi, "util": util}

        sol = root(lambda z: eval_sys(z)[0], x0, method="hybr", tol=1e-12)
        assert sol.success, f"PyCgeModel failed: {sol.message}"
        _, diag = eval_sys(sol.x)
        diag["state"] = sol.x
        diag["residual_inf"] = float(np.max(np.abs(sol.fun)))
        return diag


def run_cli_json(args: list) -> dict:
    proc = subprocess.run(
        [str(CLI_BIN)] + args, check=True, capture_output=True, text=True
    )
    return json.loads(proc.stdout)


def get_host_info() -> dict:
    cpu = "unknown"
    mem_gb = None
    try:
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        mem_gb = int(
            subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        ) / (1024**3)
    except (OSError, subprocess.CalledProcessError, ValueError):
        cpu = platform.processor() or platform.machine()
    rustc_v = subprocess.check_output(["rustc", "--version"], text=True).strip()
    clang_v = (
        subprocess.check_output(["clang", "--version"], text=True)
        .splitlines()[0]
        .strip()
    )
    return {
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu": cpu,
        "cores": os.cpu_count(),
        "ram_gb": round(mem_gb, 1) if mem_gb is not None else None,
        "rustc": rustc_v,
        "clang": clang_v,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


TOL = 1e-10
DATA = REPO_ROOT / "data"


def source_tables():
    def read(name):
        path = DATA / f"oecd_icio_2020_sam_{name}.csv"
        with path.open() as f:
            return list(csv.DictReader(f))

    factors = read("factors_fd")
    regions = list(dict.fromkeys(v["region"] for v in factors))
    sectors = list(dict.fromkeys(v["sector"] for v in factors))
    assert len(regions) == len(sectors) == 6
    arrays = {key: np.full((6, 6), np.nan) for key in ["VLAB", "VCAP", "FD", "Y"]}
    arrays.update(
        REG=regions,
        COMM=sectors,
        VINT=np.full((6, 6, 6), np.nan),
        VFOB=np.full((6, 6, 6), np.nan),
        TMS=np.full((6, 6, 6), np.nan),
    )
    for v in factors:
        pos = regions.index(v["region"]), sectors.index(v["sector"])
        for key, col in zip(
            ("VLAB", "VCAP", "FD", "Y"),
            ("labor", "capital", "final_demand", "gross_output"),
        ):
            arrays[key][pos] = float(v[col + "_usd_tn"])
    for v in read("intermediate"):
        pos = (
            regions.index(v["region"]),
            sectors.index(v["input_commodity"]),
            sectors.index(v["using_sector"]),
        )
        arrays["VINT"][pos] = float(v["flow_usd_tn"])
    for v in read("bilateral"):
        pos = (
            sectors.index(v["sector"]),
            regions.index(v["origin"]),
            regions.index(v["destination"]),
        )
        arrays["VFOB"][pos] = float(v["flow_usd_tn"])
        arrays["TMS"][pos] = float(v["tariff_power_t0"]) - 1
    arrays.update(
        CONS=arrays["FD"] * 0.75,
        INV=arrays["FD"] * 0.25,
        CO2I=np.zeros((6, 6)),
        ESUB=np.full(6, 0.8),
    )
    for value in arrays.values():
        if isinstance(value, np.ndarray):
            assert np.isfinite(value).all()
    assert not arrays["TMS"].any()
    return arrays


def network(t):
    # Allocate each destination's commodity use proportionally by supplier.
    trade = t["VFOB"]
    shares = trade / trade.sum(axis=1, keepdims=True)
    y = t["Y"].ravel()
    use = np.einsum("sod,dsj->osdj", shares, t["VINT"]).reshape(36, 36)
    a = use / y
    fd = np.einsum("sod,ds->os", shares, t["FD"]).ravel()
    assert np.max(abs(y - a @ y - fd)) < TOL
    # Each ordered pair of activities, four severity levels. Capacity is
    # unrestricted elsewhere (twice baseline exceeds all unconstrained orders).
    severity, disrupted, stimulated = np.indices((4, 36, 36)).reshape(3, -1)
    case = np.arange(severity.size)
    cap = np.repeat((2 * y)[:, None], case.size, axis=1)
    cap[disrupted, case] = y[disrupted] * (1 - 0.05 * (severity + 1))
    demand = np.repeat(fd[:, None], case.size, axis=1)
    demand[stimulated, case] *= 1.10
    scale = 1 - a.diagonal()
    a = a / scale[:, None]
    np.fill_diagonal(a, 0)
    return a, demand / scale[:, None], cap


def numpy_sweeps(a, demand, cap, x):
    for _ in range(32):
        for i in range(len(a)):
            np.minimum(demand[i] + a[i] @ x, cap[i], out=x[i])
    return x


def measure(fn, prepare):
    times = []
    for _ in range(10):
        arg = prepare()
        start = time.perf_counter_ns()
        result = fn(arg)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return times[1:], result


def comparison(times, outputs):
    medians = {k: statistics.median(v) for k, v in times.items()}
    assert all(len(v) == 9 and min(v) > 0 for v in times.values())
    assert times.keys() == outputs.keys()
    # Mean is insensitive to the number of observations. Also compare every component.
    checksums = {k: math.fsum(v.ravel()) / v.size for k, v in outputs.items()}
    diffs = {k: float(np.max(np.abs(v - outputs["rust"]))) for k, v in outputs.items()}
    delta = {k: abs(v - checksums["rust"]) for k, v in checksums.items()}
    assert all(v <= TOL for v in list(diffs.values()) + list(delta.values())), (
        diffs,
        delta,
    )
    return {
        "runs_ms": times,
        "median_ms": medians,
        "relative_to_rust": {k: v / medians["rust"] for k, v in medians.items()},
        "checksum_mean": checksums,
        "checksum_abs_diff": delta,
        "max_abs_diff": diffs,
    }


def stress(t, temp, host):
    a, fd, cap = network(t)

    def packed(x):
        return x.reshape(36, -1, 24).transpose(1, 0, 2).astype("<f8").tobytes()

    data = a.astype("<f8").tobytes() + packed(fd) + packed(cap)
    flag = (
        "-mcpu=native"
        if platform.machine() in ("arm64", "aarch64")
        else "-march=native"
    )
    host["clang_flags"] = ["-std=c99", "-O3", flag, "-pthread"]
    subprocess.run(
        ["clang", *host["clang_flags"], str(C_SRC), "-lm", "-o", str(temp / "icio")],
        check=True,
    )
    times, outputs = {}, {}
    for name, path in [
        ("rust", CLI_BIN.parent / "examples/icio"),
        ("clang", temp / "icio"),
    ]:
        run = subprocess.run([path], input=data, capture_output=True, check=True)
        outputs[name] = (
            np.frombuffer(run.stdout, "<f8")
            .reshape(-1, 36, 24)
            .transpose(1, 0, 2)
            .reshape(fd.shape)
        )
        if name == "rust":
            measurements = json.loads(run.stderr)
            cge_times = measurements["cge"], measurements["state"]
            times[name] = measurements["capacity"]
        else:
            times[name] = list(map(float, run.stderr.split()))
    times["numpy"], outputs["numpy"] = measure(
        lambda x: numpy_sweeps(a, fd, cap, x), lambda: np.zeros_like(fd)
    )
    host["R"] = None
    if shutil.which("Rscript"):
        host["R"] = subprocess.check_output(
            ["Rscript", "--version"], stderr=subprocess.STDOUT, text=True
        ).strip()
        path = temp / "matrix"
        path.write_bytes(b"".join(x.astype("<f8").tobytes() for x in [a, fd, cap]))
        result = temp / "result"
        raw = subprocess.check_output(
            ["Rscript", "--vanilla", "benchmarks/icio.R", path, result], text=True
        )
        times["R"] = list(map(float, raw.split()))
        outputs["R"] = np.fromfile(result, "<f8").reshape(fd.shape)
    stat = comparison(times, outputs)
    stat["projected_residual_inf"] = {
        k: float(np.max(abs(x - np.minimum(cap, a @ x + fd))))
        for k, x in outputs.items()
    }
    assert max(stat["projected_residual_inf"].values()) <= TOL, stat[
        "projected_residual_inf"
    ]
    stat.update(
        scenarios=fd.shape[1],
        activities=fd.shape[0],
        cells=fd.size,
        sweeps=32,
        workers_native=12,
        input_sha256=hashlib.sha256(data).hexdigest(),
        binding_cells=int(np.sum(outputs["rust"] == cap)),
    )
    return stat, cge_times


def equilibrium(t, timed):
    cge_times, state = timed
    structures = [
        {"type": "melitz", "sigma": 3.8, "pareto_k": 4.582}
        if s in ("HMF", "LMF")
        else {"type": "armington", "sigma_d": 2.0, "sigma_m": 4.0}
        for s in t["COMM"]
    ]
    model = PyCgeModel(t, structures)
    tariff = t["TMS"] + 0.05 * (1.0 - np.eye(6))
    carbon = np.zeros(6)
    timings, sol = measure(lambda _: model.solve(tariff, carbon), lambda: None)
    rust = run_cli_json(
        ["solve-static", "--icio", "data", "--import-tariff", "0.05", "--json"]
    )
    assert [v["region"] for v in rust["regions"]] == t["REG"]
    ev = sol["util"] - t["CONS"].sum(axis=1)
    stats = comparison(
        {"rust": cge_times, "scipy": timings},
        {
            "rust": np.concatenate(
                (
                    state,
                    [v["cpi"] for v in rust["regions"]],
                    [v["total_ev"] for v in rust["regions"]],
                )
            ),
            "scipy": np.concatenate((sol["state"], sol["cpi"], ev)),
        },
    )
    stats.update(
        variables=len(state),
        global_ev_usd_tn=rust["global_ev"],
        scipy_global_ev_usd_tn=float(ev.sum()),
        ev_by_region_usd_tn=dict(
            zip(t["REG"], [v["total_ev"] for v in rust["regions"]])
        ),
        mcp_residual=rust["mcp_residual_inf"],
        walras=rust["walras_residual"],
        scipy_residual=sol["residual_inf"],
        accounting_error=max(abs(v["accounting_error"]) for v in rust["regions"]),
    )
    assert (
        max(
            map(
                abs,
                [
                    stats["walras"],
                    stats["mcp_residual"],
                    stats["scipy_residual"],
                    stats["accounting_error"],
                    rust["global_ev"] - ev.sum(),
                ],
            )
        )
        <= TOL
    )
    return stats


def parity_checks(t, temp):
    path = temp / "icio.har"
    subprocess.run(
        [CLI_BIN, "har-export", "--icio", DATA, "--out", path],
        check=True,
        capture_output=True,
    )
    tables = read_har_file(path)
    for k, v in t.items():
        if k in ("REG", "COMM"):
            assert tables[k] == v
        elif k not in ("FD", "Y"):
            np.testing.assert_array_equal(tables[k].ravel(), v.astype("f4").ravel())
    sam = run_cli_json(["sam-export", "--icio", str(DATA)])
    path = temp / "model.json"
    path.write_text(json.dumps(sam))
    assert run_cli_json(["sam-export", "--sam", str(path)]) == sam
    base = run_cli_json(["solve-static", "--sam", str(path), "--json"])
    assert max(abs(r["wage"] - 1) for r in base["regions"]) <= TOL
    assert abs(base["walras_residual"]) <= TOL and abs(base["global_ev"]) <= TOL
    constrained = run_cli_json(
        [
            "solve-static",
            "--icio",
            str(DATA),
            "--quota",
            ".012",
            "--wage-floor",
            "1.01",
            "--json",
        ]
    )
    assert (
        abs(constrained["quota_quantities"][0] - 0.012) <= TOL
        and constrained["quota_rents"][0] > 0
    )
    region = constrained["regions"][0]
    assert (
        region["unemployment"] > 0 and abs(region["wage"] / region["cpi"] - 1.01) <= TOL
    )
    assert max(abs(r["accounting_error"]) for r in constrained["regions"]) <= TOL
    errors = {
        "kojima_josephy": float(
            np.max(
                np.abs(solve_kj_scipy()[0] - run_cli_json(["mcp-demo", "--json"])["x"])
            )
        )
    }
    for name in ["bhr-armington", "bhr-melitz", "gtap3x3"]:
        raw = run_cli_json(["sam-export", "--preset", name])
        nr, ns = len(raw["regions"]), len(raw["sectors"])
        arrays = {"REG": raw["regions"], "COMM": raw["sectors"]}
        for key, col in {
            "VLAB": "va_labor",
            "VCAP": "va_capital",
            "VINT": "intermediate_use",
            "VFOB": "trade_fob",
            "TMS": "base_tariffs",
            "CONS": "consumption",
            "INV": "investment",
            "CO2I": "co2_intensity",
            "ESUB": "sigma_va",
        }.items():
            shape = {
                "VINT": (nr, ns, ns),
                "VFOB": (ns, nr, nr),
                "TMS": (ns, nr, nr),
                "ESUB": (ns,),
            }.get(key, (nr, ns))
            arrays[key] = np.array(raw[col]).reshape(shape)
        structures = [
            dict(type=k.lower(), **params)
            for block in raw["sector_structures"]
            for k, params in block.items()
        ]
        ref = PyCgeModel(arrays, structures)
        scale, cbam = (0.5, 80) if name == "gtap3x3" else (0.0, 0.0)
        carbon = np.zeros(nr)
        carbon[1] = cbam
        sol = ref.solve(ref.tms * scale, carbon)
        rust = run_cli_json(
            [
                "solve-static",
                "--preset",
                name,
                "--tariff-scale",
                str(scale),
                "--cbam-eu",
                str(cbam),
                "--json",
            ]
        )
        ev = sol["util"] - arrays["CONS"].sum(axis=1)
        errors[name] = float(
            max(
                np.max(abs(ev - [r["total_ev"] for r in rust["regions"]])),
                np.max(abs(sol["w"] - [r["wage"] for r in rust["regions"]])),
            )
        )
    assert max(errors.values()) <= TOL, errors
    return errors


def table_rows(receipt):
    rows = []
    for name, title in [("capacity", "Capacity"), ("equilibrium", "Equilibrium")]:
        block = receipt[name]
        for key, label in [
            ("rust", "Rust"),
            ("clang", "Clang C99"),
            ("numpy", "NumPy"),
            ("R", "R"),
            ("scipy", "SciPy"),
        ]:
            if key in block["median_ms"]:
                rows.append(
                    f"| {title} | {label} | {block['median_ms'][key]:.6f} | {block['relative_to_rust'][key]:.4f}× | {block['max_abs_diff'][key]:.3e} | {block['checksum_abs_diff'][key]:.3e} |"
                )
    return rows


def check_saved(receipt):
    saved = json.loads(RESULTS_PATH.read_text())
    assert saved["sha256"] == receipt["sha256"]
    assert saved["totals_usd_tn"] == receipt["totals_usd_tn"]
    assert saved["capacity"]["input_sha256"] == receipt["capacity"]["input_sha256"]
    assert max(saved["regression_max_abs_diff"].values()) <= TOL
    readme = (REPO_ROOT / "README.md").read_text()
    assert all(row in readme for row in table_rows(saved))
    manifest = (DATA / "MANIFEST.md").read_text()
    for file, digest in receipt["sha256"].items():
        with (DATA / file).open() as stream:
            rows = list(csv.reader(stream))
        assert f"| {file} | {len(rows) - 1} | {len(rows[0])} | `{digest}` |" in manifest
    for region, ev in saved["equilibrium"]["ev_by_region_usd_tn"].items():
        assert f"| {region} | {ev * 1000:+.3f} |" in readme
    total = math.fsum(saved["equilibrium"]["ev_by_region_usd_tn"].values())
    assert abs(total - saved["equilibrium"]["global_ev_usd_tn"]) <= TOL
    assert f"| **Total** | **{total * 1000:+.3f}** |" in readme
    assert max(saved["capacity"]["projected_residual_inf"].values()) <= TOL
    for key in ["mcp_residual", "scipy_residual", "walras", "accounting_error"]:
        assert abs(saved["equilibrium"][key]) <= TOL
    for name in ["capacity", "equilibrium"]:
        block = saved[name]
        for engine, runs in block["runs_ms"].items():
            assert (
                len(runs) == 9
                and min(runs) > 0
                and statistics.median(runs) == block["median_ms"][engine]
            )
            assert (
                block["relative_to_rust"][engine]
                == block["median_ms"][engine] / block["median_ms"]["rust"]
            )
            assert (
                block["max_abs_diff"][engine] <= TOL
                and block["checksum_abs_diff"][engine] <= TOL
            )
            assert (
                abs(
                    block["checksum_mean"][engine]
                    - receipt[name]["checksum_mean"]["rust"]
                )
                <= TOL
            )
    for key, value in receipt["equilibrium"]["ev_by_region_usd_tn"].items():
        assert abs(value - saved["equilibrium"]["ev_by_region_usd_tn"][key]) <= TOL


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    host = get_host_info()
    host["rustflags"] = os.environ.get("RUSTFLAGS", "")
    host["blas_env"] = {
        k: os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    }
    t = source_tables()
    receipt = {
        "measured_utc": datetime.now(UTC).isoformat(),
        "host": host,
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in DATA.glob("*.csv")
        },
        "totals_usd_tn": {
            k: math.fsum(t[k].ravel()) for k in ["Y", "VLAB", "VCAP", "FD", "VINT"]
        },
    }
    receipt["totals_usd_tn"]["cross_region"] = math.fsum(
        t["VFOB"][:, ~np.eye(6, dtype=bool)].ravel()
    )
    with tempfile.TemporaryDirectory() as tmp:
        receipt["regression_max_abs_diff"] = parity_checks(t, Path(tmp))
        receipt["capacity"], cge_times = stress(t, Path(tmp), host)
    receipt["equilibrium"] = equilibrium(t, cge_times)
    for key in ["capacity", "equilibrium"]:
        print(key, receipt[key]["median_ms"], receipt[key]["max_abs_diff"])
    if "--check-only" in sys.argv:
        check_saved(receipt)
    else:
        RESULTS_PATH.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
