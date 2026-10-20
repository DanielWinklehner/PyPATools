"""
analytic_quadrupole_triplet.py -- an electrostatic quadrupole triplet (and its magnetic equivalent) from a small
JSON spec: look at it, check Maxwell's equations, and turn it into a gridded Field for the fast (trilinear, GPU)
tracking path.

    1. write the spec, read it back with quadrupoles_from_spec -> three ElectrostaticQuadrupole, one CompositeField
    2. the magnetic equivalent: same placement and angles, G0 = gE / v (the same focusing for H2+ at 68.4 keV)
    3. plots: g(z) per quad; E and B components along z on and off axis
    4. Maxwell: max |div F| r0 / F_body(r0) inside r <= r0/2, 3/4 r0, r0 vs the expansion order (curl is 0 exactly)
    5. sample the triplet onto a 1 mm grid (with the potential), save it (.pickle, and a coarser .comsol), load it
       back with Field.from_file and compare with the analytic field (interpolation error)
    6. compose: magnetic triplet + an axial cyclotron fringe field map (gridded) in one CompositeField; rotation by
       superposition (cos 2a normal + sin 2a skew)

Placement: the HCHC-1.5 triplet t1 in the deck frame (beam along +z): z_c and L_eff from the Enge fits to its BEM
bases (examples/analytic_quadrupole_vs_bem.py), angles R + 16 / 24 / 24 deg with R = -87.34 deg. The voltages are
only examples. CPU only.

Usage:
    python analytic_quadrupole_triplet.py [--out DIR]
"""

import argparse
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from PyPATools.field import (AnalyticQuadrupole, CompositeField, Field, beam_rigidity,  # noqa: E402
                             maxwell_residuals, quadrupoles_from_spec)

R_DEG = -87.337
SPEC = {
    "defaults": {"kind": "electric", "r0": 0.018, "order": 2, "gradient_factor": 0.993, "enge": "hchc_equad"},
    "quads": [
        {"name": "q1", "z_c": -0.2334, "L_eff": 0.0443, "V0": 6000.0, "alpha_deg": R_DEG + 16.0},
        {"name": "q2", "z_c": -0.1820, "L_eff": 0.0422, "V0": -6500.0, "alpha_deg": R_DEG + 24.0},
        {"name": "q3", "z_c": -0.1359, "L_eff": 0.0345, "V0": 5000.0, "alpha_deg": R_DEG + 24.0},
    ],
}
H2_MASS_MEV = 1877.27                    # H2+ (PyPATools.species 'H2_1+' gives the same to 1e-5)
EKIN_MEV = 0.0684


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                                                 "analytic_quadrupole_triplet"))
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. spec -> quads ---------------------------------------------------------------------------------------
    spec_file = os.path.join(a.out, "triplet_spec.json")
    with open(spec_file, "w") as fh:
        json.dump(SPEC, fh, indent=1)
    equads = quadrupoles_from_spec(spec_file)
    etrip = CompositeField(equads, [1.0] * len(equads))
    for q in equads:
        print(q)

    # 2. the magnetic equivalent: G0 = gE / v gives the same k = G0 / (B rho) = gE / (B rho v)
    brho, v = beam_rigidity(H2_MASS_MEV, EKIN_MEV)
    mspec = {"defaults": dict(SPEC["defaults"], kind="magnetic", enge="cosy_quad"), "quads": []}
    mspec["defaults"].pop("gradient_factor")
    for q, d in zip(equads, SPEC["quads"]):
        md = {k: val for k, val in d.items() if k != "V0"}
        md["G0"] = q.body_gradient / v
        mspec["quads"].append(md)
    mquads = quadrupoles_from_spec(mspec)
    mtrip = sum(mquads)
    print("B rho = {:.4f} T m, v = {:.4e} m/s; magnetic G0 = {} T/m".format(
        brho, v, ", ".join("{:+.2f}".format(q.G0) for q in mquads)))
    for qe, qm in zip(equads, mquads):
        ke = qe.focusing_strength(H2_MASS_MEV, EKIN_MEV)
        km = qm.focusing_strength(H2_MASS_MEV, EKIN_MEV)
        print("  {}: k = {:+.1f} m^-2 (electric), {:+.1f} m^-2 (magnetic), integrated k L = {:+.4f}".format(
            qe.label, ke, km, ke * qe.L_eff))

    # 3. profiles and components ------------------------------------------------------------------------------
    z = np.linspace(-0.30, -0.08, 2201)
    fig, ax = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for qe, qm in zip(equads, mquads):
        ax[0].plot(1e3 * z, qe.profile(z), label="{} electric ({}), L_eff {:.1f} mm".format(
            qe.label, "hchc_equad", 1e3 * qe.L_eff))
        ax[0].plot(1e3 * z, qm.profile(z), ":", label="{} magnetic (cosy_quad)".format(qm.label))
    ax[0].set_ylabel("g(z)")
    ax[0].legend(fontsize=7, ncol=2)
    for (x, y), ls in (((0.0, 0.0), "-"), ((0.005, 0.0), "--"), ((0.0035, 0.0035), ":")):
        pts = np.column_stack([np.full_like(z, x), np.full_like(z, y), z])
        E = etrip(pts)
        B = mtrip(pts)
        for c, col in zip(range(3), ("C0", "C1", "C2")):
            ax[1].plot(1e3 * z, 1e-3 * E[:, c], col + ls, lw=1,
                       label="E{} at ({:.1f}, {:.1f}) mm".format("xyz"[c], 1e3 * x, 1e3 * y))
            ax[2].plot(1e3 * z, B[:, c], col + ls, lw=1, label="B{} at ({:.1f}, {:.1f}) mm".format(
                "xyz"[c], 1e3 * x, 1e3 * y))
    ax[1].set_ylabel("E [kV/m]")
    ax[2].set_ylabel("B [T]")
    ax[2].set_xlabel("z [mm] (deck frame, beam along +z)")
    for a_ in ax[1:]:
        a_.legend(fontsize=6, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "triplet_profiles_components.png"), dpi=120)
    plt.close(fig)

    # 4. Maxwell residuals vs order -----------------------------------------------------------------------------
    rng = np.random.default_rng(1)
    table = {}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for j, q0 in enumerate((equads[0], mquads[0])):
        za, zb = q0.profile.z_range(1e-4)
        rows = {}
        for frac in (0.5, 0.75, 1.0):
            r = frac * q0.r0 * np.sqrt(rng.uniform(0, 1, 20000))
            t = rng.uniform(0, 2 * np.pi, 20000)
            pts = np.column_stack([r * np.cos(t), r * np.sin(t), rng.uniform(za, zb, 20000)])
            mx, rms = [], []
            for order in range(5):
                q = q0.copy(order=order)
                res = maxwell_residuals(q, pts)
                d = np.abs(res["div"]) / abs(q.body_gradient)        # |div F| r0 / |F_body(r0)|
                mx.append(float(d.max()))
                rms.append(float(np.sqrt(np.mean(d ** 2))))
                assert np.abs(res["curl"]).max() <= 1e-9 * abs(q.body_gradient)
            rows[frac] = {"max": mx, "rms": rms}
            ax[j].semilogy(range(5), mx, "o-", label="max, r <= {:.2f} r0".format(frac))
            ax[j].semilogy(range(5), rms, "s--", label="rms, r <= {:.2f} r0".format(frac))
        table[q0.kind] = rows
        ax[j].set_title("{} {} ({} Enge, L_eff {:.1f} mm)".format(q0.kind, q0.label, q0.profile._coeffs_spec,
                                                                  1e3 * q0.L_eff))
        ax[j].set_xlabel("order L (transverse field to g^(2L), axial to g^(2L+1))")
        ax[j].set_ylabel("|div F| r0 / F_body(r0)")
        ax[j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "maxwell_residuals_vs_order.png"), dpi=120)
    plt.close(fig)
    print("Maxwell: max (rms) of |div F| r0 / F_body(r0); curl F = 0 to rounding at every order")
    for kind, rows in table.items():
        for frac, r in rows.items():
            print("  {:<9s} r <= {:.2f} r0: ".format(kind, frac) + "  ".join(
                "L={} {:.1e} ({:.1e})".format(o, m, s) for o, (m, s) in enumerate(zip(r["max"], r["rms"]))))

    # 5. sample, save, load, compare -----------------------------------------------------------------------------
    t0 = time.time()
    bounds = ((-0.015, 0.015), (-0.015, 0.015), (-0.30, -0.08))
    grid_field = etrip.to_field(bounds=bounds, spacing=1e-3, label="analytic e-triplet, 1 mm")
    print("sampled {} nodes in {:.1f} s; field_type {}, potential {}".format(
        int(np.prod([len(grid_field.grid[k]) for k in "xyz"])), time.time() - t0, grid_field.field_type,
        grid_field.grid_potential is not None))
    pk = os.path.join(a.out, "etriplet_1mm.pickle")
    grid_field.save(pk)
    coarse = etrip.to_field(bounds=bounds, spacing=2.5e-3, label="analytic e-triplet, 2.5 mm")
    cs = os.path.join(a.out, "etriplet_2p5mm.comsol")
    coarse.save(cs)
    back = Field.from_file(pk)
    back_c = Field.from_file(cs)
    r = 0.6 * 0.018 * np.sqrt(rng.uniform(0, 1, 5000))
    t = rng.uniform(0, 2 * np.pi, 5000)
    pts = np.column_stack([r * np.cos(t), r * np.sin(t), rng.uniform(-0.27, -0.11, 5000)])
    exact = etrip(pts)
    scale = np.abs(exact).max()
    for name, f in (("1 mm pickle", back), ("2.5 mm comsol", back_c)):
        d = np.linalg.norm(f(pts) - exact, axis=1) / scale
        print("  {:<14s} interpolation error inside r < 0.6 r0: max {:.2e}, rms {:.2e} of max|E|".format(
            name, d.max(), np.sqrt(np.mean(d ** 2))))
    dphi = np.abs(back.potential(pts) - etrip.potential(pts)).max()
    print("  potential from the 1 mm pickle: max error {:.2f} V (phi up to {:.0f} V)".format(
        dphi, np.abs(etrip.potential(pts)).max()))

    # 6. composition and rotation by superposition -------------------------------------------------------------
    gx = np.linspace(-0.04, 0.04, 9)
    gz = np.linspace(-0.35, 0.0, 36)
    bz = 0.05 + 0.30 * (gz + 0.35) / 0.35                                 # a crude axial fringe, 0.05 -> 0.35 T
    vals = {"x": np.zeros((9, 9, 36)), "y": np.zeros((9, 9, 36)), "z": np.broadcast_to(bz, (9, 9, 36)).copy()}
    bmap = Field.from_arrays(grid={"x": gx, "y": gx, "z": gz}, values=vals, label="axial fringe (toy)")
    btotal = bmap + mtrip
    probe = np.array([[0.004, -0.002, -0.2334]])
    print("B map + magnetic triplet at", probe[0], ":", btotal(probe)[0], "T  (map alone", bmap(probe)[0], ")")
    q1 = equads[0]
    a_deg = 7.5
    turned = AnalyticQuadrupole.superpose(q1.normal_form(), q1.skew_form(), a_deg, scale=q1.V0)
    print("q1 turned by {} deg via cos/sin superposition vs direct: max diff {:.2e} V/m".format(
        a_deg, np.abs(turned(pts) - q1.rotated(a_deg)(pts)).max()))
    with open(os.path.join(a.out, "maxwell_residuals.json"), "w") as fh:
        json.dump(table, fh, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
