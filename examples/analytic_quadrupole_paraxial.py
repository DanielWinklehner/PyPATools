"""
analytic_quadrupole_paraxial.py -- paraxial check of the analytic quadrupoles (PyPATools.field.ElectrostaticQuadrupole
and MagneticQuadrupole): a few H2+ test rays at 68.4 keV, tracked through one quad of each kind with PyPATools' own
relativistic RK4 pusher (no other field), against

  * soft   -- the linear map of the same profile, x'' = -k0 g(z) x integrated (what the 3D field must reproduce),
  * hard   -- the hard-edge thick lens of the same effective length, drifts to the effective field boundaries,
  * hard+F -- the same with a first-order fringe matrix [[1 + k0 I1, k0 I2], [0, 1 - k0 I1]] at each edge,

for L_eff / r0 = 1 .. 6 at one body strength: k0 of a 6 kV electrostatic quad with r0 = 18 mm (gE = 2 V0 / r0^2,
k0 = gE / (B rho v) ~ 270 m^-2); the magnetic quad gets the equivalent gradient G0 = gE / v ~ 14.5 T/m. Each kind uses
its default Enge profile (electric: the BEM-fitted plate-terminated set 'hchc_equad'; magnetic: COSY's 'cosy_quad').

Matrices come from central differences of +-eps rays (eps = 0.1 mm / 0.1 mrad); the focal length is f = -1 / M21.
CPU only. Output: a table on stdout, a JSON and a figure in --out.

Usage:
    python analytic_quadrupole_paraxial.py [--out DIR]
"""

import argparse
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from PyPATools.field_src.analytic_quadrupole import (ElectrostaticQuadrupole, MagneticQuadrupole,  # noqa: E402
                                                     beam_rigidity, fringe_corrected_matrix, paraxial_matrix)
from PyPATools.pusher import Pusher  # noqa: E402
from PyPATools.species import IonSpecies  # noqa: E402

R0 = 0.018
V0 = 6000.0
EKIN_MEV = 0.0684
EPS = 1e-4


class _Zero:
    def __call__(self, pts):
        return np.zeros((len(np.atleast_2d(pts)), 3))


def tracked_matrices(efield, bfield, ion, z_in, z_out, v0, step=2.5e-4):
    """(Mx, My) from 8 rays (+-eps in position and angle, each plane) pushed with Pusher('rk4_rel')."""
    rays = []
    for plane in (0, 1):
        for pos, ang in ((EPS, 0.0), (-EPS, 0.0), (0.0, EPS), (0.0, -EPS)):
            r = np.zeros(3)
            s = np.zeros(2)
            r[plane] = pos
            s[plane] = ang
            r[2] = z_in
            rays.append((r, s))
    r0 = np.array([r for r, _ in rays])
    slopes = np.array([s for _, s in rays])
    vel = v0 * np.column_stack([slopes, np.ones(len(rays))]) / np.sqrt(1.0 + (slopes ** 2).sum(1))[:, None]
    dt = step / v0
    nsteps = int(np.ceil((z_out - z_in) / step)) + 4
    pusher = Pusher(ion, algorithm="rk4_rel")
    rh, vh, _ = pusher.track_batch(r0, vel, efield, bfield, nsteps, dt)
    out = np.empty((len(rays), 4))                                       # x, x', y, y' at z_out
    for i in range(len(rays)):
        z = rh[:, i, 2]
        k = np.nonzero(z >= z_out)[0][0]
        f = (z_out - z[k - 1]) / (z[k] - z[k - 1])
        r = rh[k - 1, i] + f * (rh[k, i] - rh[k - 1, i])
        v = vh[k - 1, i] + f * (vh[k, i] - vh[k - 1, i])
        out[i] = r[0], v[0] / v[2], r[1], v[1] / v[2]
    mats = []
    for plane in (0, 1):
        o = out[4 * plane:4 * plane + 4]
        c = 2 * plane
        mats.append(np.array([[(o[0, c] - o[1, c]) / (2 * EPS), (o[2, c] - o[3, c]) / (2 * EPS)],
                              [(o[0, c + 1] - o[1, c + 1]) / (2 * EPS), (o[2, c + 1] - o[3, c + 1]) / (2 * EPS)]]))
    return mats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                                                 "analytic_quadrupole_paraxial"))
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    ion = IonSpecies("H2_1+")
    brho, v0 = beam_rigidity(ion.mass_mev, EKIN_MEV, 1.0)
    gE = 2.0 * V0 / R0 ** 2
    k0 = gE / (brho * v0)
    print("H2+ {:.1f} keV: B rho = {:.5f} T m, v = {:.4e} m/s; gE = {:.4e} V/m^2 (V0 = {:.0f} V, r0 = {:.0f} mm), "
          "k0 = {:.1f} m^-2, magnetic equivalent G0 = {:.2f} T/m".format(1e3 * EKIN_MEV, brho, v0, gE, V0, 1e3 * R0,
                                                                         k0, gE / v0))
    rows = []
    for kind in ("electric", "magnetic"):
        for lr in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
            L = lr * R0
            if kind == "electric":
                q = ElectrostaticQuadrupole(r0=R0, L_eff=L, body_gradient=gE)
                efield, bfield = q, _Zero()
            else:
                q = MagneticQuadrupole(r0=R0, L_eff=L, body_gradient=gE / v0)
                efield, bfield = _Zero(), q
            prof = q.profile
            assert abs(q.focusing_strength(ion.mass_mev, EKIN_MEV) - k0) < 1e-9 * k0
            z_in, z_out = prof.z_range(1e-7)
            mx, my = tracked_matrices(efield, bfield, ion, z_in, z_out, v0)
            row = {"kind": kind, "L_over_r0": lr, "enge": prof._coeffs_spec, "z_in": z_in, "z_out": z_out}
            for plane, m_tr, k in (("x", mx, k0), ("y", my, -k0)):
                soft = paraxial_matrix(prof, k, z_in, z_out, n_steps=8000)
                hard = fringe_corrected_matrix(prof, k, z_in, z_out, first_order=False)
                corr = fringe_corrected_matrix(prof, k, z_in, z_out)
                f_tr = -1.0 / m_tr[1, 0]
                row[plane] = {
                    "M_tracked": m_tr.tolist(), "M_soft": soft.tolist(), "M_hard": hard.tolist(),
                    "M_fringe": corr.tolist(), "f_tracked": f_tr, "f_soft": -1.0 / soft[1, 0],
                    "f_hard": -1.0 / hard[1, 0], "f_fringe": -1.0 / corr[1, 0],
                    "dM_tracked_soft": float(np.abs(m_tr - soft).max()),
                    "dM_hard_soft": float(np.abs(hard - soft).max()),
                    "dM_fringe_soft": float(np.abs(corr - soft).max()),
                    "det_tracked": float(np.linalg.det(m_tr)),
                }
            rows.append(row)
            print("{:<9s} L/r0 {:3.1f}  ".format(kind, lr) + "   ".join(
                "{}: f {:+8.4f} m  tracked-soft {:.1e}  hard {:+6.2f} %  hard+F {:+6.2f} %".format(
                    pl, row[pl]["f_tracked"], row[pl]["dM_tracked_soft"],
                    100 * (row[pl]["f_hard"] / row[pl]["f_soft"] - 1),
                    100 * (row[pl]["f_fringe"] / row[pl]["f_soft"] - 1))
                for pl in ("x", "y")))
    with open(os.path.join(a.out, "analytic_quadrupole_paraxial.json"), "w") as fh:
        json.dump({"k0": k0, "brho": brho, "v": v0, "gE": gE, "rows": rows}, fh, indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for j, kind in enumerate(("electric", "magnetic")):
        rr = [r for r in rows if r["kind"] == kind]
        lrs = [r["L_over_r0"] for r in rr]
        for pl, ls in (("x", "-"), ("y", "--")):
            ax[j].plot(lrs, [100 * (r[pl]["f_hard"] / r[pl]["f_tracked"] - 1) for r in rr], "C1o" + ls,
                       label="hard edge, " + pl)
            ax[j].plot(lrs, [100 * (r[pl]["f_fringe"] / r[pl]["f_tracked"] - 1) for r in rr], "C0s" + ls,
                       label="hard edge + 1st-order fringe, " + pl)
            ax[j].plot(lrs, [100 * (r[pl]["f_soft"] / r[pl]["f_tracked"] - 1) for r in rr], "k." + ls,
                       label="soft-edge linear map, " + pl)
        ax[j].axhline(0.0, color="0.6", lw=0.8)
        ax[j].set_xlabel("L_eff / r0")
        ax[j].set_ylabel("focal length vs tracked [%]")
        ax[j].set_title("{} quad, k0 = {:.0f} m^-2 ({} Enge)".format(kind, k0, rr[0]["enge"]))
        ax[j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "analytic_quadrupole_paraxial.png"), dpi=120)
    print("wrote", a.out)
    return rows


if __name__ == "__main__":
    main()
