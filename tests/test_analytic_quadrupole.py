"""Tests for the analytic quadrupole fields (field_src/analytic_quadrupole.py) and the FieldBase / Field hooks they
use (algebra on every FieldBase, to_field sampling, Field.potential, field_type metadata).

Synthetic cases only, CPU only; the comparison with the HCHC-1.5 BEM bases is examples/analytic_quadrupole_vs_bem.py.

Run: python tests/test_analytic_quadrupole.py   (or via pytest)
"""

import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import PyPATools.field as field_module  # noqa: E402
from PyPATools.field import CompositeField, Field  # noqa: E402
from PyPATools.field_src.analytic_quadrupole import (AnalyticQuadrupole, ElectrostaticQuadrupole,  # noqa: E402
                                                     EngeProfile, HardEdgeProfile, MagneticQuadrupole,
                                                     TabulatedProfile, beam_rigidity, extract_quadrupole_profile,
                                                     fringe_corrected_matrix, maxwell_residuals, paraxial_matrix,
                                                     quadrupole_system, quadrupoles_from_spec, thick_lens_matrix)

R0 = 0.018
RNG = np.random.default_rng(20261015)
ASYM_IN = (0.1, 5.2, -1.4, 0.9)          # an asymmetric pair of 4-coefficient edges
ASYM_OUT = (-0.2, 4.1, -0.8, 0.5)


def bore_points(profile, n=4000, r_frac=1.0, tol=1e-4, center=(0.0, 0.0)):
    za, zb = profile.z_range(tol)
    r = R0 * r_frac * np.sqrt(RNG.uniform(0.0, 1.0, n))
    t = RNG.uniform(0.0, 2.0 * np.pi, n)
    return np.column_stack([center[0] + r * np.cos(t), center[1] + r * np.sin(t), RNG.uniform(za, zb, n)])


def quads(order=2, alpha=17.0, offset=(1.5e-3, -0.7e-3)):
    prof = EngeProfile(0.04, -0.01, R0, ASYM_IN, ASYM_OUT)
    return (ElectrostaticQuadrupole(V0=6000.0, r0=R0, profile=prof, alpha_deg=alpha, offset=offset, order=order),
            MagneticQuadrupole(G0=15.0, r0=R0, profile=prof, alpha_deg=alpha, offset=offset, order=order))


# ---------------------------------------------------------------- exports and profiles

def test_exports_from_field_namespace():
    assert field_module.AnalyticQuadrupole is AnalyticQuadrupole
    assert field_module.EngeProfile is EngeProfile
    assert "MagneticQuadrupole" in dir(field_module)
    with pytest.raises(AttributeError):
        field_module.NoSuchThing  # noqa: B018


def test_enge_single_edge_matches_closed_form_logistic():
    """A two-coefficient edge is a logistic: the EFB sits at s = -a1/a2 and the jets reproduce sigma's derivatives."""
    a1, a2 = 0.3, 4.0
    prof = EngeProfile(2.0, 0.0, R0, (a1, a2))       # 2 m long: the exit edge is exactly 1 near the entrance
    D = 2 * R0
    assert prof._sb_in == pytest.approx(-a1 / a2, abs=1e-9)
    z = np.linspace(prof._z1 - 3 * D, prof._z1 + 3 * D, 41)
    d = prof.derivs(z, 3)
    # g = sigma(t), t = -(a1 + a2 (z1 - z) / D), dt/dz = a2 / D
    t = -(a1 + a2 * (prof._z1 - z) / D)
    s = 1.0 / (1.0 + np.exp(-t))
    c = a2 / D
    exact = [s, c * s * (1 - s), c ** 2 * s * (1 - s) * (1 - 2 * s), c ** 3 * s * (1 - s) * (1 - 6 * s + 6 * s * s)]
    for k in range(4):
        np.testing.assert_allclose(d[k], exact[k], rtol=1e-10, atol=1e-12 * np.max(np.abs(exact[k])))


@pytest.mark.parametrize("combine", ["product", "sum"])
@pytest.mark.parametrize("l_over_r0", [1.0, 2.0, 3.0, 6.0])
def test_enge_effective_length_is_exact(combine, l_over_r0):
    for coeffs, exit_coeffs in (("cosy_quad", None), (ASYM_IN, ASYM_OUT)):
        prof = EngeProfile(l_over_r0 * R0, 0.123, R0, coeffs, exit_coeffs, combine=combine)
        z = np.linspace(prof.z_c - 0.5, prof.z_c + 0.5, 400001)
        assert np.trapezoid(prof(z), z) == pytest.approx(l_over_r0 * R0, rel=1e-9)
        if l_over_r0 >= 6.0:
            assert prof.l_edges == pytest.approx(prof.L_eff, rel=1e-9)     # no overlap: edges at z_c -+ L_eff/2


def test_enge_derivatives_match_finite_differences():
    prof = EngeProfile(0.035, 0.0, R0, ASYM_IN, ASYM_OUT)
    z = np.linspace(-0.05, 0.05, 23)
    d = prof.derivs(z, 6)
    h = 1e-6
    for k in range(1, 7):
        fd = (prof.derivs(z + h, k - 1)[k - 1] - prof.derivs(z - h, k - 1)[k - 1]) / (2 * h)
        assert np.max(np.abs(fd - d[k])) < 1e-6 * np.max(np.abs(d[k]))


def test_enge_fit_recovers_a_known_profile():
    truth = EngeProfile(0.047, 0.012, R0, ASYM_IN, ASYM_OUT)
    z = np.arange(-0.08, 0.10, 0.5e-3)
    data = 0.987 * truth(z)
    prof, info = EngeProfile.fit(z, data, R0, n_coeffs=4)
    assert info["amplitude"] == pytest.approx(0.987, rel=1e-6)
    assert info["max_abs"] < 1e-6
    assert prof.L_eff == pytest.approx(truth.L_eff, rel=1e-6)
    assert prof.z_c == pytest.approx(truth.z_c, abs=1e-7)
    np.testing.assert_allclose(prof.derivs(z, 2), truth.derivs(z, 2), atol=1e-5 * np.abs(truth.derivs(z, 2)).max())
    # the fitted coefficients are referenced to the EFB: re-referencing them again changes nothing
    c_in, c_out = prof.efb_coeffs()
    np.testing.assert_allclose(c_in, prof.coeffs, atol=1e-6)
    np.testing.assert_allclose(c_out, prof.coeffs_exit, atol=1e-6)


def test_tabulated_profile_smooths_with_analytic_derivatives():
    truth = EngeProfile(0.05, 0.0, R0)
    z = np.arange(-0.12, 0.12, 0.1e-3)
    tab = TabulatedProfile(z, truth(z), sigma=0.2e-3)
    assert tab.L_eff == pytest.approx(truth.L_eff, rel=1e-6)
    zz = np.linspace(-0.06, 0.06, 101)
    dt, de = tab.derivs(zz, 3), truth.derivs(zz, 3)
    for k, tol in enumerate((1e-4, 1e-3, 2e-3, 1e-2)):
        assert np.max(np.abs(dt[k] - de[k])) < tol * np.max(np.abs(de[k])), k
    h = 1e-6                                             # its derivatives are those of its own values
    fd = (tab(zz + h) - tab(zz - h)) / (2 * h)
    assert np.max(np.abs(fd - dt[1])) < 1e-6 * np.max(np.abs(dt[1]))


# ---------------------------------------------------------------- the 3D field

@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_jacobian_potential_and_curl(order):
    for q in quads(order):
        pts = bore_points(q.profile, 300, r_frac=0.8, center=q.offset)
        J = q.gradient(pts)
        Jfd = np.empty_like(J)
        gp = np.empty((len(pts), 3))
        for k in range(3):
            d = np.zeros(3)
            d[k] = 1e-7
            Jfd[:, :, k] = (q(pts + d) - q(pts - d)) / 2e-7
            gp[:, k] = -(q.potential(pts + d) - q.potential(pts - d)) / 2e-7
        scale = np.abs(J).max()
        assert np.abs(J - Jfd).max() < 1e-6 * scale
        assert np.abs(gp - q(pts)).max() < 1e-6 * np.abs(q(pts)).max()     # field = -grad(potential)
        res = maxwell_residuals(q, pts)
        assert np.abs(res["curl"]).max() < 1e-9 * scale                     # a gradient field: curl-free exactly


def test_divergence_residual_falls_with_order_inside_half_bore():
    prof = EngeProfile(2 * R0, 0.0, R0)                  # COSY default, quad twice as long as its bore radius
    pts = bore_points(prof, 6000, r_frac=0.5)
    rel = []
    for order in range(5):
        q = ElectrostaticQuadrupole(V0=1000.0, r0=R0, profile=prof, order=order)
        rel.append(np.abs(maxwell_residuals(q, pts)["div"]).max() / q.body_gradient)   # = |div| r0 / F_body(r0)
    assert all(b < 0.5 * a for a, b in zip(rel, rel[1:])), rel
    assert rel[2] < 5e-3, rel


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_integrated_transverse_field_is_the_pure_quadrupole(order):
    """Every fringe term carries a total z-derivative, so integral F dz = body quad * L_eff at any radius."""
    for q in quads(order=order, alpha=0.0, offset=(0.0, 0.0)):
        za, zb = q.profile.support()
        z = np.linspace(za, zb, 20001)
        for x, y in ((0.3 * R0, 0.0), (0.0, 0.5 * R0), (0.6 * R0, -0.4 * R0)):
            F = q(np.column_stack([np.full_like(z, x), np.full_like(z, y), z]))
            integral = np.trapezoid(F, z, axis=0)
            Gl = q.integrated_gradient
            expect = (-Gl * x, Gl * y, 0.0) if q.kind == "electric" else (Gl * y, Gl * x, 0.0)
            np.testing.assert_allclose(integral, expect, atol=1e-7 * abs(Gl) * R0)


def test_hard_edge_limit_is_a_pure_quadrupole():
    G0, L = 12.0, 0.05
    steep = MagneticQuadrupole(G0=G0, r0=R0, L_eff=L, enge=(0.0, 400.0), order=2)
    hard = MagneticQuadrupole(G0=G0, r0=R0, profile=HardEdgeProfile(L), order=2)
    pts = np.column_stack([RNG.uniform(-0.01, 0.01, 200), RNG.uniform(-0.01, 0.01, 200),
                           RNG.uniform(-0.4 * L, 0.4 * L, 200)])
    pure = G0 * np.column_stack([pts[:, 1], pts[:, 0], np.zeros(len(pts))])
    np.testing.assert_allclose(hard(pts), pure, atol=1e-12)
    np.testing.assert_allclose(steep(pts), pure, atol=1e-9 * G0 * R0)
    outside = pts + np.array([0.0, 0.0, L])
    np.testing.assert_allclose(hard(outside), 0.0, atol=0.0)


@pytest.mark.parametrize("order", [0, 2, 3])
def test_rotation_by_superposition_is_exact(order):
    for q in quads(order, alpha=11.0):
        pts = bore_points(q.profile, 500, r_frac=0.9, center=q.offset)
        strength = q._strength[1]
        for a in (-37.0, 8.0, 63.0):
            turned = q.rotated(a)
            sup = AnalyticQuadrupole.superpose(q.normal_form(), q.skew_form(), a, scale=strength)
            np.testing.assert_allclose(sup(pts), turned(pts), atol=1e-10 * np.abs(turned(pts)).max())
            np.testing.assert_allclose(sup.potential(pts), turned.potential(pts),
                                       atol=1e-10 * np.abs(turned.potential(pts)).max())


def test_pole_conventions_and_focusing_signs():
    V0, G0, L = 5000.0, 10.0, 0.2
    qe = ElectrostaticQuadrupole(V0=V0, r0=R0, L_eff=L, order=0)
    qm = MagneticQuadrupole(G0=G0, r0=R0, L_eff=L, order=0)
    gE = 2 * V0 / R0 ** 2
    x = 1e-3
    np.testing.assert_allclose(qe([[x, 0, 0], [0, x, 0]]), [[-gE * x, 0, 0], [0, gE * x, 0]], rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(qm([[x, 0, 0], [0, x, 0]]), [[0, G0 * x, 0], [G0 * x, 0, 0]], rtol=1e-12, atol=1e-15)
    # electrodes: +V0 on the x axis, -V0 on the y axis (pole tips at r0)
    np.testing.assert_allclose(qe.potential([[R0, 0, 0], [0, R0, 0], [-R0, 0, 0]]), [V0, -V0, V0], rtol=1e-12)
    # magnetic: N poles (high psi, B = -grad psi leaves them) at 135 / 315 deg, S poles at 45 / 225 deg
    c = R0 / math.sqrt(2)
    psi = qm.potential([[-c, c, 0], [c, -c, 0], [c, c, 0], [-c, -c, 0]])
    assert psi[0] > 0 and psi[1] > 0 and psi[2] < 0 and psi[3] < 0
    # a positive ion moving along +z is pushed back towards the axis in x by both
    v = np.array([0.0, 0.0, 2.56e6])
    assert qe([[x, 0, 0]])[0, 0] < 0
    assert np.cross(v, qm([[x, 0, 0]])[0])[0] < 0
    assert qm.pole_angle_deg - qe.pole_angle_deg == 45.0


def test_mirror_frame_rules():
    """z -> -z: B (pseudovector) -> (-Bx, -By, Bz) is the same magnet with G0 -> -G0, z_c -> -z_c and the edges
    swapped; E (true vector) -> (Ex, Ey, -Ez) keeps V0."""
    p = EngeProfile(0.04, -0.02, R0, ASYM_IN, ASYM_OUT)
    pm = EngeProfile(0.04, 0.02, R0, ASYM_OUT, ASYM_IN)
    qm, qmm = MagneticQuadrupole(G0=14.0, r0=R0, profile=p), MagneticQuadrupole(G0=-14.0, r0=R0, profile=pm)
    qe, qem = ElectrostaticQuadrupole(V0=7e3, r0=R0, profile=p), ElectrostaticQuadrupole(V0=7e3, r0=R0, profile=pm)
    pts = bore_points(p, 300, r_frac=0.8)
    mir = pts * np.array([1.0, 1.0, -1.0])
    np.testing.assert_allclose(qmm(mir), qm(pts) * np.array([-1.0, -1.0, 1.0]), atol=1e-12 * 14.0)
    np.testing.assert_allclose(qem(mir), qe(pts) * np.array([1.0, 1.0, -1.0]), atol=1e-9 * 7e3 / R0)


# ---------------------------------------------------------------- gridded Fields

def test_sampled_field_interpolation_error_is_second_order():
    """Trilinear interpolation of the sampled map converges like h^2 (rms over random points inside 0.6 r0)."""
    rng = np.random.default_rng(7)
    q = ElectrostaticQuadrupole(V0=6000.0, r0=R0, L_eff=0.045, alpha_deg=-71.2, order=2)
    za, zb = q.profile.z_range(1e-4)
    pts = np.column_stack([rng.uniform(-0.6 * R0, 0.6 * R0, 3000), rng.uniform(-0.6 * R0, 0.6 * R0, 3000),
                           rng.uniform(za + 0.01, zb - 0.01, 3000)])
    exact = q(pts)
    scale = np.abs(exact).max()
    rms, mx = [], []
    for h in (R0 / 4, R0 / 8, R0 / 16):
        f = q.to_field(bounds=((-0.75 * R0, 0.75 * R0),) * 2 + ((za, zb),), spacing=h, interpolator_backend="numba")
        d = np.linalg.norm(f(pts) - exact, axis=1) / scale
        rms.append(np.sqrt(np.mean(d ** 2)))
        mx.append(d.max())
    assert rms[0] / rms[1] > 3.5 and rms[1] / rms[2] > 3.5, rms
    assert rms[2] < 1e-3 and mx[2] < 1e-2, (rms, mx)


def test_to_field_like_and_subgrid_align_with_a_map():
    gx = np.linspace(-0.03, 0.03, 25)
    gz = np.linspace(-0.1, 0.1, 81)
    zero = {c: np.zeros((25, 25, 81)) for c in "xyz"}
    bmap = Field.from_arrays(grid={"x": gx, "y": gx, "z": gz}, values=zero, label="map")
    with pytest.warns(UserWarning, match="r_max"):                       # +-30 mm grid, r0 = 18 mm
        MagneticQuadrupole(G0=15.0, r0=R0, L_eff=0.05, z_c=0.01).to_field(like=bmap)
    q = MagneticQuadrupole(G0=15.0, r0=R0, L_eff=0.05, z_c=0.01, r_max=0.025)
    on_map = q.to_field(like=bmap)
    assert np.all(on_map.grid_values["y"][0] == 0.0)                     # x = -30 mm lies beyond r_max
    for c in "xyz":
        np.testing.assert_array_equal(on_map.grid[c], bmap.grid[c])
    sub = q.to_field(like=bmap, bounds=((-0.01, 0.01), (-0.01, 0.01), (-0.05, 0.08)))
    assert sub.grid["x"][0] == pytest.approx(-0.01) and len(sub.grid["x"]) == 9
    assert np.all(np.isin(sub.grid["z"], bmap.grid["z"]))
    X, Y, Z = np.meshgrid(sub.grid["x"], sub.grid["y"], sub.grid["z"], indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    np.testing.assert_allclose(sub.grid_values["y"].ravel(), q(nodes)[:, 1], rtol=0, atol=1e-15)
    # node-by-node superposition with the map, as spyral_inflector's superpose_basis does
    total = Field.from_arrays(grid=bmap.grid, values={c: bmap.grid_values[c] + on_map.grid_values[c] for c in "xyz"})
    probe = np.array([[0.004, -0.002, 0.012]])
    assert np.abs(total(probe) - q(probe)).max() < 0.02 * np.abs(q(probe)).max()
    assert on_map.field_type == "magnetic" and on_map.metadata["units"]["field"] == "T"


def test_sampled_field_save_and_load_round_trip(tmp_path):
    q = ElectrostaticQuadrupole(V0=3500.0, r0=R0, L_eff=0.04, z_c=-0.23, alpha_deg=-71.2)
    f = q.to_field(spacing=R0 / 6)
    assert f.grid_potential is not None and f.field_type == "electric"
    pts = np.array([[0.003, -0.002, -0.23], [-0.005, 0.004, -0.215]])
    fn = str(tmp_path / "q.pickle")
    f.save(fn)
    g = Field.from_file(fn)
    np.testing.assert_allclose(g(pts), f(pts), rtol=1e-12)
    np.testing.assert_allclose(g.potential(pts), f.potential(pts), rtol=1e-12)
    assert g.field_type == "electric" and g.metadata["description"]["kind"] == "electric"
    np.testing.assert_allclose(f.potential(pts), q.potential(pts), atol=0.02 * 3500.0)   # trilinear phi, h = r0/6
    fc = str(tmp_path / "q.comsol")
    f.save(fc)
    with open(fc) as fh:
        assert "Ex (V/m)" in fh.read(2000)
    h = Field.from_file(fc)
    assert h.field_type == "electric"
    np.testing.assert_allclose(h(pts), f(pts), rtol=1e-8, atol=1e-8 * np.abs(f(pts)).max())


def test_algebra_composes_analytic_and_gridded_fields():
    qe, qm = quads(order=1)
    pts = bore_points(qe.profile, 200, r_frac=0.5, center=qe.offset)
    gx = np.linspace(-0.25, 0.25, 11)
    vals = {"x": np.zeros((11, 11, 11)), "y": np.zeros((11, 11, 11)), "z": np.full((11, 11, 11), 0.3)}
    bz = Field.from_arrays(grid={"x": gx, "y": gx, "z": gx}, values=vals)
    for total in (bz + qm, qm + bz):
        np.testing.assert_allclose(total(pts), qm(pts) + np.array([0.0, 0.0, 0.3]), atol=1e-12)
    triple = sum([qe, qe.rotated(90.0), qe])
    assert isinstance(triple, CompositeField) and len(triple.fields) == 3
    np.testing.assert_allclose(triple(pts), qe(pts), atol=1e-9 * np.abs(qe(pts)).max())   # +90 deg = -1x
    np.testing.assert_allclose(triple.potential(pts), qe.potential(pts), atol=1e-9 * 6000)
    np.testing.assert_allclose((2.0 * qe)(pts), 2.0 * qe(pts))
    np.testing.assert_allclose((-qe)(pts), -qe(pts))
    np.testing.assert_allclose((qe - qe)(pts), 0.0, atol=0.0)
    assert triple.field_type == "electric" and CompositeField([qe, qm], [1, 1]).field_type is None
    with pytest.raises(NotImplementedError):
        (qe + bz).potential(pts)                          # the map has no potential


def test_spec_round_trip_and_system():
    spec = json.dumps({
        "defaults": {"kind": "electric", "r0": R0, "order": 2, "enge": "cosy_quad"},
        "quads": [{"name": "q1", "z_c": -0.234, "L_eff": 0.058, "V0": 6250.0, "alpha_deg": -71.2},
                  {"name": "q2", "z_c": -0.182, "L_eff": 0.046, "V0": -6750.0, "alpha_deg": -63.3},
                  {"name": "q3", "V0": 5000.0, "alpha_deg": -63.3,
                   "profile": {"type": "enge", "L_eff": 0.04, "z_c": -0.135, "coeffs": list(ASYM_IN),
                               "coeffs_exit": list(ASYM_OUT)}}]})
    qs = quadrupoles_from_spec(spec)
    assert [q.label for q in qs] == ["q1", "q2", "q3"]
    pts = np.column_stack([RNG.uniform(-5e-3, 5e-3, 300), RNG.uniform(-5e-3, 5e-3, 300),
                           RNG.uniform(-0.3, -0.1, 300)])
    system = quadrupole_system(spec)
    np.testing.assert_allclose(system(pts), sum(q(pts) for q in qs), rtol=1e-12)
    for q in qs:
        back = AnalyticQuadrupole.from_dict(json.loads(json.dumps(q.to_dict())))
        assert type(back) is ElectrostaticQuadrupole
        np.testing.assert_allclose(back(pts), q(pts), rtol=1e-12, atol=1e-9)


def test_extracted_profile_recovers_gradient_and_angle():
    """The plane-by-plane multipole fit spans the order-2 series exactly (r^2, r^4, r^6 quad terms): exact recovery,
    on grid nodes and on rings; with the r^6 term left out a sharp fringe biases g."""
    q = ElectrostaticQuadrupole(V0=3500.0, r0=R0, L_eff=0.05, alpha_deg=17.0, order=2)
    f = q.to_field(bounds=((-0.012, 0.012), (-0.012, 0.012), (-0.08, 0.08)), spacing=1e-3, include_potential=False)
    ext = extract_quadrupole_profile(f, "electric", r_fit=0.006)
    assert ext["alpha_deg"] == pytest.approx(17.0, abs=1e-9)
    g = q.profile(ext["z"])
    assert np.abs(ext["gradient"] / q.body_gradient - g).max() < 1e-9
    assert np.abs(ext["skew_gradient"]).max() < 1e-9 * q.body_gradient
    biased = extract_quadrupole_profile(f, "electric", r_fit=0.006, quad_terms=2)
    assert 1e-4 < np.abs(biased["gradient"] / q.body_gradient - g).max() < 1e-2
    qm = MagneticQuadrupole(G0=9.0, r0=R0, L_eff=0.05, alpha_deg=-30.0)
    ext_m = extract_quadrupole_profile(qm, "magnetic", r_fit=0.006, z=np.linspace(-0.05, 0.05, 21))
    assert ext_m["alpha_deg"] == pytest.approx(-30.0, abs=1e-9)
    assert np.abs(ext_m["gradient"] / 9.0 - qm.profile(ext_m["z"])).max() < 1e-9


# ---------------------------------------------------------------- paraxial optics

def test_fringe_corrections_approach_the_soft_edge_map():
    prof = EngeProfile(3 * R0, 0.0, R0)
    k0 = 300.0
    z_in, z_out = -0.15, 0.15
    soft = paraxial_matrix(prof, k0, z_in, z_out, n_steps=6000)
    hard = fringe_corrected_matrix(prof, k0, z_in, z_out, first_order=False)
    corr = fringe_corrected_matrix(prof, k0, z_in, z_out)
    assert np.linalg.det(soft) == pytest.approx(1.0, abs=1e-10)
    assert np.abs(corr - soft).max() < 0.5 * np.abs(hard - soft).max()
    steep = EngeProfile(3 * R0, 0.0, R0, (0.0, 400.0))
    np.testing.assert_allclose(paraxial_matrix(steep, k0, -0.03, 0.03, 12000),
                               thick_lens_matrix(0.0, 0.03 - 1.5 * R0) @ thick_lens_matrix(k0, 3 * R0)
                               @ thick_lens_matrix(0.0, 0.03 - 1.5 * R0), atol=2e-4)


def _track_rk4(efield, bfield, r, v, q_over_m, z_end, dt):
    """Relativistic RK4 in (r, u = gamma v), stopping each particle at the plane z_end (linear interpolation)."""
    c = 299792458.0

    def deriv(r, u):
        g = np.sqrt(1.0 + np.sum(u * u, axis=1) / c ** 2)[:, None]
        vel = u / g
        return vel, q_over_m * (efield(r) + np.cross(vel, bfield(r)))
    u = v / np.sqrt(1.0 - np.sum(v * v, axis=1) / c ** 2)[:, None]
    for _ in range(100000):
        k1r, k1u = deriv(r, u)
        k2r, k2u = deriv(r + 0.5 * dt * k1r, u + 0.5 * dt * k1u)
        k3r, k3u = deriv(r + 0.5 * dt * k2r, u + 0.5 * dt * k2u)
        k4r, k4u = deriv(r + dt * k3r, u + dt * k3u)
        rn = r + dt / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
        un = u + dt / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
        if np.all(rn[:, 2] >= z_end):
            f = ((z_end - r[:, 2]) / (rn[:, 2] - r[:, 2]))[:, None]
            return r + f * (rn - r), u + f * (un - u)
        r, u = rn, un
    raise RuntimeError("did not reach z_end")


def test_tracked_rays_match_the_paraxial_matrix():
    """A few H2+ rays at 68.4 keV through one quad of each kind: the 3D field reproduces the linear soft-edge map."""
    mass_mev, ekin = 2.01533 * 931.49410242, 0.0684
    brho, v = beam_rigidity(mass_mev, ekin)
    q_over_m = 1.602176634e-19 / (mass_mev * 1.602176634e-13 / 299792458.0 ** 2)
    prof = EngeProfile(2.5 * R0, 0.0, R0)
    k0 = 250.0
    qe = ElectrostaticQuadrupole(r0=R0, profile=prof, body_gradient=k0 * brho * v)
    qm = MagneticQuadrupole(r0=R0, profile=prof, body_gradient=k0 * brho)
    zero = AnalyticQuadrupole("magnetic", r0=R0, profile=prof, body_gradient=0.0)
    z_in, z_out = prof.z_range(1e-7)
    expect = paraxial_matrix(prof, k0, z_in, z_out, n_steps=4000)
    eps = 1e-5
    for efield, bfield in ((qe, zero), (zero, qm)):
        x0 = np.array([eps, -eps, 0.0, 0.0])
        xp0 = np.array([0.0, 0.0, eps, -eps])
        r = np.column_stack([x0, np.zeros(4), np.full(4, z_in)])
        vel = np.column_stack([v * xp0, np.zeros(4), v * np.ones(4)]) / np.sqrt(1 + xp0 ** 2)[:, None]
        r1, u1 = _track_rk4(efield, bfield, r, vel, q_over_m, z_out, dt=0.001 / v)
        x1, xp1 = r1[:, 0], u1[:, 0] / u1[:, 2]
        M = np.array([[(x1[0] - x1[1]) / (2 * eps), (x1[2] - x1[3]) / (2 * eps)],
                      [(xp1[0] - xp1[1]) / (2 * eps), (xp1[2] - xp1[3]) / (2 * eps)]])
        np.testing.assert_allclose(M, expect, atol=2e-4)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
