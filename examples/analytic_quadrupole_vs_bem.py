"""
analytic_quadrupole_vs_bem.py -- the analytic electrostatic quadrupoles (PyPATools.field.ElectrostaticQuadrupole)
against the HCHC-1.5 BEM quad bases of spyral_inflector.

Each basis ef_itp_q<i>.pickle is the vacuum E field of quad i ALONE at +-3500 V (D<4i>, D<4i+1> at +3500 V,
D<4i+2>, D<4i+3> at -3500 V, every other electrode grounded), in the deck frame, with the whole system turned by
R = exit_plane.json rotation_deg and quad i by an extra 16 / 24 (/ 24) deg (reload_q<i>.json rotate_quads).
For every quad this script

  1. extracts the on-axis gradient profile from the BEM grid nodes (a plane-by-plane multipole fit inside r_fit),
     g_BEM(z) = normal gradient / (2 V0 / r0^2), with the field's own angle along z;
  2. fits Enge edges to it (asymmetric, n coefficients per edge) and the body factor kappa;
  3. builds the analytic quad -- V0 = 3500 V, r0 = 18 mm, kappa, alpha = R + extra, order 2 -- and compares E at
     the BEM nodes with r < 15 mm over the quad region (EFBs -+ 1.5 r0): max and rms |dE| / peak |E_BEM|;
  4. repeats 3 for the literature default (COSY Enge set at the fitted L_eff, z_c, kappa), a hard edge, the
     symmetric fit, and the expansion orders 0..3.

The pickles are read once, read-only; nothing is written next to them. Output (JSON + figures) goes to --out.
CPU only (CUDA_VISIBLE_DEVICES is cleared before PyPATools is imported).

Usage:
    python analytic_quadrupole_vs_bem.py [--out DIR] [--runs d1 t1] [--n-coeffs 4]
"""

import argparse
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only: the GPU is busy with tracking runs

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from PyPATools.field import Field  # noqa: E402
from PyPATools.field_src.analytic_quadrupole import (ElectrostaticQuadrupole, EngeProfile,  # noqa: E402
                                                     HardEdgeProfile, TabulatedProfile, extract_quadrupole_profile)

RUNS = {
    "d1": {"dir": r"E:\HCHC1.5\Results\final\d1", "quads": 2,
           "note": "doublet: 55 / ~73 mm quads, 5 mm plates, 5 mm gaps, 17.5 mm holes, 2.5 mm grid"},
    "t1": {"dir": r"E:\HCHC1.5\Results\triplet\t1", "quads": 3,
           "note": "triplet: 40 / 40 / ~34 mm quads, 2 mm plates, 4 mm gaps, 23 / 17.5 mm holes, 5 mm grid"},
}
V_UNIT = 3500.0
R_COMPARE = 0.015          # compare inside r < 15 mm (pole tips at 18 mm)
NOISE_FLOOR = 0.014        # BEM-to-BEM, fraction of peak |E| (spyral_inflector studies)


def quad_geometry(run_dir, i):
    """Nominal geometry of quad i (0-based) from geometry/summary.json, exit_plane.json and reload_q<i>.json."""
    with open(os.path.join(run_dir, "geometry", "summary.json")) as fh:
        summary = json.load(fh)
    with open(os.path.join(run_dir, "exit_plane.json")) as fh:
        rot = float(json.load(fh)["rotation_deg"])
    with open(os.path.join(run_dir, "basis", "reload_q{}.json".format(i + 1))) as fh:
        reload = json.load(fh)
    knobs = summary["knobs"]
    dz = 1e-3 * float(summary.get("dz_mm") or 0.0)
    z_start = float(knobs["quad_z{}".format(i + 1)]) + dz
    z_mesh = float(reload["quad_field_check"]["quad{}".format(i + 1)]["z_m"])   # centre of the pole mesh
    volts = {k: v for k, v in reload["voltages"].items() if v != 0.0}
    return {"r0": float(knobs["quad_bore"]), "z_start": z_start, "z_c_mesh": z_mesh,
            "L_pole": 2.0 * (z_mesh - z_start), "alpha_deg": rot + float(reload["rotate_quads"][i]),
            "rotation_R_deg": rot, "extra_deg": float(reload["rotate_quads"][i]),
            "plate_gap": knobs.get("plate_gap"), "plate_thickness": knobs.get("plate_thickness"),
            "aper_hole": knobs.get("aper_hole"), "entrance_hole": knobs.get("entrance_hole"),
            "volts": volts, "dz_m": dz}


def compare(model, nodes, e_bem, sel_r, peak):
    """max and rms of |E_model - E_BEM| / peak over the selected nodes, and the same inside r < 10 mm."""
    d = np.linalg.norm(model(nodes) - e_bem, axis=1) / peak
    r = np.hypot(nodes[:, 0], nodes[:, 1])
    inner = r < 0.010
    return {"max": float(d.max()), "rms": float(np.sqrt(np.mean(d ** 2))),
            "max_r10": float(d[inner].max()), "rms_r10": float(np.sqrt(np.mean(d[inner] ** 2))), "_d": d}


def run_quad(tag, run_dir, i, n_coeffs, out_dir, plt):
    t0 = time.time()
    geo = quad_geometry(run_dir, i)
    r0 = geo["r0"]
    fn = os.path.join(run_dir, "basis", "ef_itp_q{}.pickle".format(i + 1))
    bem = Field.from_file(fn)                                         # read-only; loaded once
    grid = bem.grid
    h = float(grid["x"][1] - grid["x"][0])
    # multipole fit on the nodes: 2.5 mm grid -> r_fit 10 mm (~50 nodes), all harmonics, quad terms to r^6;
    # 5 mm grid -> 12.5 mm (21 nodes), up to m = 4, quad terms to r^4 (more terms fit the noise of 21 nodes)
    if h < 4e-3:
        r_fit, harmonics, quad_terms = 0.010, (0, 1, 2, 3, 4, 6), 3
    else:
        r_fit, harmonics, quad_terms = 0.0125, (0, 1, 2, 3, 4), 2
    ext = extract_quadrupole_profile(bem, "electric", r_fit=r_fit, alpha_deg=geo["alpha_deg"], harmonics=harmonics,
                                     quad_terms=quad_terms)
    g_ideal = 2.0 * V_UNIT / r0 ** 2
    z = ext["z"]
    g_bem = ext["gradient"] / g_ideal
    body = np.abs(ext["gradient"]) > 0.05 * np.abs(ext["gradient"]).max()
    w = ext["gradient"][body] ** 2
    ang = np.radians(2.0 * ext["angle_deg"][body])
    alpha_field = 0.5 * np.degrees(np.arctan2((w * np.sin(ang)).sum(), (w * np.cos(ang)).sum()))

    fits = {}
    for name, nc, sym in (("asym", n_coeffs, False), ("sym", n_coeffs, True), ("asym2", 2, False),
                          ("asym3", 3, False), ("asym6", 6, False)):
        prof, info = EngeProfile.fit(z, g_bem, r0, n_coeffs=nc, symmetric=sym)
        fits[name] = (prof, info)
    prof, info = fits["asym"]
    kappa = info["amplitude"]

    # comparison nodes: r < 15 mm, z between the EFBs -+ 1.5 r0
    X, Y, Z = np.meshgrid(grid["x"], grid["y"], grid["z"], indexing="ij")
    zlo = prof.z_c - 0.5 * prof.L_eff - 1.5 * r0
    zhi = prof.z_c + 0.5 * prof.L_eff + 1.5 * r0
    sel = (X ** 2 + Y ** 2 < R_COMPARE ** 2) & (Z >= zlo) & (Z <= zhi)
    nodes = np.column_stack([X[sel], Y[sel], Z[sel]])
    e_bem = np.column_stack([bem.grid_values[c][sel] for c in "xyz"]) * bem.scaling
    peak = float(np.linalg.norm(e_bem, axis=1).max())

    def quad(profile, order=2, alpha=geo["alpha_deg"], factor=kappa):
        return ElectrostaticQuadrupole(V0=V_UNIT, r0=r0, profile=profile, gradient_factor=factor,
                                       alpha_deg=alpha, order=order)
    variants = {
        "fit_asym_o2": quad(prof),
        "fit_sym_o2": quad(fits["sym"][0], factor=fits["sym"][1]["amplitude"]),
        "fit_asym2_o2": quad(fits["asym2"][0], factor=fits["asym2"][1]["amplitude"]),
        "fit_asym3_o2": quad(fits["asym3"][0], factor=fits["asym3"][1]["amplitude"]),
        "fit_asym6_o2": quad(fits["asym6"][0], factor=fits["asym6"][1]["amplitude"]),
        "fit_asym_o0": quad(prof, order=0),
        "fit_asym_o1": quad(prof, order=1),
        "fit_asym_o3": quad(prof, order=3),
        "fit_asym_o2_field_angle": quad(prof, alpha=alpha_field),
        "cosy_default_o2": quad(EngeProfile(prof.L_eff, prof.z_c, r0, "cosy_quad")),
        # the extracted profile itself, Gaussian-smoothed by one grid step: an entire function (no complex poles,
        # unlike an Enge edge), so the r-series does not diverge towards the poles
        "tabulated_o2": quad(TabulatedProfile(z, g_bem / kappa, sigma=h)),
        "hard_edge": quad(HardEdgeProfile(prof.L_eff, prof.z_c)),
    }
    errors = {k: compare(m, nodes, e_bem, sel, peak) for k, m in variants.items()}

    # the optically relevant measure: the transverse kick integrated along straight lines z = zlo..zhi through
    # every (x, y) grid line with r < 15 mm, model vs BEM, relative to the BEM kick on that line
    iz = (grid["z"] >= zlo) & (grid["z"] <= zhi)
    zl = grid["z"][iz]
    Xl, Yl = np.meshgrid(grid["x"], grid["y"], indexing="ij")
    lines = (Xl ** 2 + Yl ** 2 < R_COMPARE ** 2) & (Xl ** 2 + Yl ** 2 > 0.0)
    kick_bem = np.stack([np.trapezoid(bem.grid_values[c][lines][:, iz], zl, axis=1) for c in "xy"], axis=1)
    lx, ly = Xl[lines], Yl[lines]
    lpts = np.column_stack([np.repeat(lx, len(zl)), np.repeat(ly, len(zl)), np.tile(zl, len(lx))])
    r_line = np.hypot(lx, ly)
    kicks = {}
    for k in ("fit_asym_o2", "fit_sym_o2", "tabulated_o2", "cosy_default_o2", "hard_edge"):
        e = variants[k](lpts).reshape(len(lx), len(zl), 3)
        km = np.trapezoid(e[:, :, :2], zl, axis=1)
        rel = np.linalg.norm(km - kick_bem, axis=1) / np.linalg.norm(kick_bem, axis=1)
        inner = r_line < 0.010
        kicks[k] = {"max_r10": float(rel[inner].max()), "rms_r10": float(np.sqrt(np.mean(rel[inner] ** 2))),
                    "max_r15": float(rel.max()), "rms_r15": float(np.sqrt(np.mean(rel ** 2)))}

    # non-quadrupole content of the BEM field along the quad (inside r_fit): on-axis field and m = 0 lens term
    dip = np.hypot(*ext["dipole"]) if ext["dipole"] is not None else np.zeros_like(z)
    inq = (z >= zlo) & (z <= zhi)
    em = prof.edge_moments()
    result = {
        "run": tag, "quad": "q{}".format(i + 1), "file": fn, "note": RUNS[tag]["note"], "geometry": geo,
        "grid_step_m": h, "r_fit_m": r_fit, "harmonics": list(harmonics), "quad_terms": quad_terms,
        "alpha_nominal_deg": geo["alpha_deg"], "alpha_field_deg": float(alpha_field),
        "kappa": kappa, "L_eff_m": prof.L_eff, "z_c_m": prof.z_c, "z_efb_m": list(prof.z_efb),
        "L_eff_minus_L_pole_mm": 1e3 * (prof.L_eff - geo["L_pole"]),
        "z_c_minus_mesh_centre_mm": 1e3 * (prof.z_c - geo["z_c_mesh"]),
        "edge_moments": em,
        "enge_in": prof.coeffs.tolist(), "enge_out": prof.coeffs_exit.tolist(),
        "enge_sym": fits["sym"][0].coeffs.tolist(), "kappa_sym": fits["sym"][1]["amplitude"],
        "profile_fit_rms": {k: v[1]["rms"] for k, v in fits.items()},
        "profile_fit_max": {k: v[1]["max_abs"] for k, v in fits.items()},
        "peak_E_V_per_m": peak, "n_nodes": int(len(nodes)),
        "errors": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in errors.items()},
        "integrated_kick_errors": kicks,
        "spec": {"name": "{}_{}".format(tag, "q{}".format(i + 1)), "kind": "electric", "r0": r0, "V0": V_UNIT,
                 "gradient_factor": kappa, "alpha_deg": geo["alpha_deg"], "order": 2,
                 "profile": prof.to_dict()},
        "dipole_over_peak_max": float(dip[inq].max() * r_fit / peak) if dip.size else None,
        "on_axis_E_max_V_per_m": float(dip[inq].max()) if dip.size else None,
        "axial_term_over_quad_max": float(np.abs(ext["axial"][inq]).max() / np.abs(ext["gradient"][inq]).max()),
        "skew_over_normal_max_body": float(np.abs(ext["skew_gradient"][body]).max()
                                           / np.abs(ext["gradient"][body]).max()),
        "seconds": time.time() - t0,
    }

    if plt is not None:
        fig, ax = plt.subplots(2, 2, figsize=(12, 8))
        zz = np.linspace(z.min(), z.max(), 2000)
        a = ax[0, 0]
        a.plot(1e3 * z, g_bem, "k.", ms=4, label="BEM (multipole fit, r < {:.1f} mm)".format(1e3 * r_fit))
        a.plot(1e3 * zz, kappa * prof(zz), "C0-", label="Enge fit, {} coeff. asym.".format(n_coeffs))
        a.plot(1e3 * zz, fits["sym"][1]["amplitude"] * fits["sym"][0](zz), "C2--", label="Enge fit, symmetric")
        a.plot(1e3 * zz, kappa * EngeProfile(prof.L_eff, prof.z_c, r0, "cosy_quad")(zz), "C1:",
               label="COSY default, same L_eff")
        a.axvspan(1e3 * geo["z_start"], 1e3 * (geo["z_start"] + geo["L_pole"]), color="0.9", label="poles")
        a.set_xlabel("z [mm] (deck frame)")
        a.set_ylabel("gradient / (2 V0 / r0^2)")
        a.set_title("{} {}: kappa {:.4f}, L_eff {:.2f} mm (poles {:.1f} mm)".format(
            tag, result["quad"], kappa, 1e3 * prof.L_eff, 1e3 * geo["L_pole"]))
        a.legend(fontsize=8)
        a = ax[0, 1]
        a.plot(1e3 * z, g_bem - kappa * prof(z), "C0.-", ms=3, label="BEM - fit (asym)")
        a.plot(1e3 * z, g_bem - fits["sym"][1]["amplitude"] * fits["sym"][0](z), "C2.-", ms=3, label="BEM - fit (sym)")
        a.set_xlabel("z [mm]")
        a.set_ylabel("profile residual")
        a.legend(fontsize=8)
        a = ax[1, 0]
        a.plot(1e3 * z[body], ext["angle_deg"][body] - geo["alpha_deg"], "C3.-", label="field angle - nominal [deg]")
        a.plot(1e3 * z[body], 100 * ext["skew_gradient"][body] / np.abs(ext["gradient"]).max(), "C4.-",
               label="skew / peak normal [%]")
        a.plot(1e3 * z, 100 * dip * R_COMPARE / peak, "C5.-", label="on-axis |E| x 15 mm / peak [%]")
        a.set_xlabel("z [mm]")
        a.legend(fontsize=8)
        a = ax[1, 1]
        zn = nodes[:, 2]
        for k, col in (("fit_asym_o2", "C0"), ("cosy_default_o2", "C1"), ("hard_edge", "C7")):
            dd = errors[k]["_d"]
            zu = np.unique(zn)
            a.plot(1e3 * zu, [100 * dd[zn == v].max() for v in zu], col + ".-", ms=3, label=k)
        a.axhline(100 * NOISE_FLOOR, color="k", ls=":", label="BEM noise floor")
        a.set_xlabel("z [mm]")
        a.set_ylabel("max |dE| / peak |E| [%], r < 15 mm")
        a.set_yscale("log")
        a.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "{}_{}.png".format(tag, result["quad"])), dpi=120)
        plt.close(fig)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                                                 "analytic_quadrupole_vs_bem"))
    p.add_argument("--runs", nargs="+", default=list(RUNS))
    p.add_argument("--n-coeffs", type=int, default=4)
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args(argv)
    if os.path.abspath(a.out).lower().startswith(r"e:\hchc1.5"):
        raise SystemExit("refusing to write into the HCHC1.5 results tree")
    os.makedirs(a.out, exist_ok=True)
    plt = None
    if not a.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    results = []
    for tag in a.runs:
        run = RUNS[tag]
        for i in range(run["quads"]):
            res = run_quad(tag, run["dir"], i, a.n_coeffs, a.out, plt)
            results.append(res)
            e = res["errors"]
            print("{} {}: alpha {:+.2f} deg (field {:+.2f}), kappa {:.4f}, L_eff {:.2f} mm = poles {:+.2f} mm, "
                  "z_c {:+.2f} mm from the pole centre; profile fit rms {:.2e}".format(
                      tag, res["quad"], res["alpha_nominal_deg"], res["alpha_field_deg"], res["kappa"],
                      1e3 * res["L_eff_m"], res["L_eff_minus_L_pole_mm"], res["z_c_minus_mesh_centre_mm"],
                      res["profile_fit_rms"]["asym"]))
            for k in ("fit_asym_o2", "fit_sym_o2", "fit_asym_o0", "fit_asym_o1", "fit_asym_o3", "tabulated_o2",
                      "cosy_default_o2", "hard_edge"):
                print("    {:<18s} max {:6.2f} %  rms {:6.3f} %   (r < 10 mm: max {:6.2f} %, rms {:6.3f} %)".format(
                    k, 100 * e[k]["max"], 100 * e[k]["rms"], 100 * e[k]["max_r10"], 100 * e[k]["rms_r10"]))
            for k, v in res["integrated_kick_errors"].items():
                print("    kick {:<18s} r < 10 mm: max {:6.3f} %, rms {:6.3f} %   r < 15 mm: max {:6.3f} %, "
                      "rms {:6.3f} %".format(k, 100 * v["max_r10"], 100 * v["rms_r10"], 100 * v["max_r15"],
                                             100 * v["rms_r15"]))
            print("    on-axis |E| up to {:.0f} V/m; m=0 term up to {:.2e} of the quad term; skew/normal {:.1e}; "
                  "{:.0f} s".format(res["on_axis_E_max_V_per_m"], res["axial_term_over_quad_max"],
                                    res["skew_over_normal_max_body"], res["seconds"]))
    with open(os.path.join(a.out, "analytic_quadrupole_vs_bem.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    # the fitted quads as specs for PyPATools.field.quadrupoles_from_spec (unit voltage 3500 V: scale V0 to use)
    for tag in a.runs:
        quads = [r["spec"] for r in results if r["run"] == tag]
        with open(os.path.join(a.out, "hchc_{}_quads_fitted.json".format(tag)), "w") as fh:
            json.dump({"note": "fitted to the BEM bases of {} ({}); V0 = 3500 V is the basis unit, alpha_deg = R + "
                               "extra of the basis; deck frame".format(RUNS[tag]["dir"], RUNS[tag]["note"]),
                       "quads": quads}, fh, indent=1)
    print("wrote", a.out)
    return results


if __name__ == "__main__":
    main()
