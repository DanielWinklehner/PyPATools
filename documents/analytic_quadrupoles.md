# Analytic 3D quadrupole fields with fringe fields (electrostatic and magnetic)

PyPATools, `src/PyPATools/field_src/analytic_quadrupole.py` (2026-10-15). Requested by D. Winklehner for the
HCHC-1.5 axial injection line: RFQ, a quadrupole triplet, then the spiral inflector. The line sits inside the yoke
bore (radius 49 mm) and the cyclotron's axial fringe field (0.05 to 0.35 T).

The quads are about as long as their bore, so the fringe fields dominate and a hard-edge model is not good enough.
These classes give closed-form, Maxwell-consistent 3D fields for both kinds. They plug into the `Field` machinery:
they compose with gridded maps, sample onto grids for the fast trilinear (GPU) tracking path, and save and load like
any map.

## 1. API at a glance

```python
from PyPATools.field import (ElectrostaticQuadrupole, MagneticQuadrupole, AnalyticQuadrupole, EngeProfile,
                             TabulatedProfile, HardEdgeProfile, quadrupoles_from_spec, quadrupole_system,
                             extract_quadrupole_profile, maxwell_residuals, beam_rigidity, ENGE_PRESETS)

q = ElectrostaticQuadrupole(V0=6250.0, r0=0.018, L_eff=0.058, z_c=-0.234, alpha_deg=-71.2)  # 'hchc_equad' fringes
m = MagneticQuadrupole(G0=15.0, r0=0.018, L_eff=0.05, z_c=-0.2, enge="cosy_quad", order=2)

E = q(pts)                  # (N, 3) V/m        -- a FieldBase: callable on (N, 3) points [m]
phi = q.potential(pts)      # (N,) V, E = -grad(phi) exactly (magnetic: psi [T m], B = -grad(psi))
J = q.gradient(pts)         # (N, 3, 3) analytic Jacobian dF_j/dx_k (symmetric: curl = 0)

triplet = quadrupole_system("triplet.json")          # CompositeField of the quads in a JSON spec
total_B = bmap + sum(magnetic_quads)                 # gridded map + analytic quads (any FieldBase composes)
grid = triplet.to_field(like=spiral_basis)           # sample onto another Field's grid -> plain gridded Field
grid = q.to_field(spacing=1e-3)                      # default box: r0 around the axis, the fringe z range
grid.save("q1.pickle"); Field.from_file("q1.pickle") # like any map; the potential travels with the pickle
```

| object | what it is |
|---|---|
| `AnalyticQuadrupole(kind, *, r0, profile or L_eff/z_c/enge, V0 / G0 / B_tip / body_gradient, gradient_factor=1, alpha_deg=0, offset=(0, 0), order=2, r_max=None)` | the field; `kind` is `'electric'` or `'magnetic'` |
| `ElectrostaticQuadrupole(V0=..., ...)`, `MagneticQuadrupole(G0=..., ...)` | the same with the kind fixed |
| `.field_type`, `.units`, `.potential_units` | `'electric'`/`'magnetic'`, `'V/m'`/`'T'`, `'V'`/`'T m'` (the `Field` metadata convention) |
| `.body_gradient`, `.V0`, `.G0`, `.L_eff`, `.z_c`, `.integrated_gradient` | strength [V/m^2 or T/m], equivalent pole voltage, effective length, centre, gradient x L_eff |
| `.focusing_strength(mass_mev, ekin_mev, charge_state=1)` | body k [1/m^2]: G0/(B rho), or gE/(B rho v) |
| `.copy(**changes)`, `.rotated(da)`, `.shifted(dz, dx, dy)` | modified copies |
| `.normal_form(unit)`, `.skew_form(unit)`, `AnalyticQuadrupole.superpose(N, S, a, scale)` | unit normal / +45 deg skew forms; `scale (cos 2a N + sin 2a S)` |
| `.to_field(like=..., x/y/z=..., bounds=..., spacing=..., include_potential=None)` | sampled gridded `Field` (metadata: field_type, units, the quad's `to_dict()`) |
| `.to_dict()`, `AnalyticQuadrupole.from_dict(d)`, `quadrupoles_from_spec(spec)` | JSON round trip; spec = `{"defaults": {...}, "quads": [{...}, ...]}` |
| `EngeProfile(L_eff, z_c, r0, coeffs, coeffs_exit=None, scale='diameter', combine='product')` | two Enge edges; `L_eff` exact; `.fit(z, g, r0, n_coeffs=4)` |
| `TabulatedProfile(z, g, sigma=None)` | measured/computed on-axis profile, Gaussian-smoothed, analytic derivatives |
| `HardEdgeProfile(L_eff, z_c)` | the hard-edge limit (pure 2D quad inside, nothing outside) |
| `extract_quadrupole_profile(field, kind, r_fit=...)` | g(z), field angle, dipole and m = 0 content of any 3D field (e.g. a BEM map) |
| `maxwell_residuals(field, pts)` | div and curl (analytic Jacobian, or central differences) |
| `paraxial_matrix`, `thick_lens_matrix`, `fringe_corrected_matrix` | linear optics of a profile (soft edge; hard edge; hard edge + first-order fringe matrices) |

Everything is CPU and numpy/scipy. Evaluation costs about 0.7 us per point at order 2 (100k random points in
66 ms). Sampling is faster, because the profile is evaluated once per z plane: the full 81 x 81 x 141 BEM grid
takes 0.28 s per quad, or 0.05 s with `r_max` = 20 mm.

### Hooks added to `field.py` (backward compatible)

* `FieldBase` now carries the field algebra. `+`, `-`, `*` and `sum([...])` moved up from `Field` with unchanged
  semantics; `__radd__`, `__rsub__` and unary `-` are new. Analytic fields, `CompositeField` and `ScaledField`
  therefore compose like gridded maps, in either order, and `q1 + q2 + q3` builds one flat `CompositeField`.
* `FieldBase.to_field(...)` samples any field onto a regular grid. The grid can be another Field's grid
  (`like=`, optionally a node-aligned sub-grid via `bounds=`), explicit axes, or bounds plus a spacing. The result is
  a plain `Field.from_arrays` map that works with every interpolator backend and with `save`/`from_file`, and adds
  to `like` node by node through `grid_values`.
* `FieldBase.potential(pts)` is optional and raises `NotImplementedError` by default. `Field.from_arrays(...,
  potential=phi)` stores a nodal scalar potential, `Field.potential(pts)` interpolates it (with `scaling`),
  `Field.grid_potential` returns it, and `save_pickle` / `.pickle` loading persist it. Old pickles load without it;
  older PyPATools ignores the new key. `CompositeField`, `ScaledField` and `TimedField` forward the potential.
* `Field.field_type` reports `'magnetic'` / `'electric'`. The loaders always returned it but `from_file` dropped it.
  It is now kept in `metadata`, and `save('x.comsol')` labels the columns `Ex (V/m)` / `Bx (T)` accordingly instead
  of always `B (T)`.
* The analytic names are re-exported from `PyPATools.field` lazily (PEP 562), like the other field classes, so
  either module can be imported first.

## 2. Physics

### The series

A straight quad with strength G(z) = G0 g(z) has, in a charge- and current-free bore, a scalar potential that is
a power series in r. Keeping only the 2-theta harmonic, i.e. the pure quadrupole family (Wollnik; Venturini and
Dragt's generalized gradients with m = 2):

```
U(x, y, z) = sum_{l=0..L} k_l g^(2l)(z) Re[c* w^2 rho^l],   w = x + i y,  rho = x^2 + y^2,  c* = exp(-2 i theta_p)
k_l = (-1)^l 2 / (4^l l! (l+2)!) = 1, -1/12, 1/384, -1/23040, ...
```

The recursion k_(l+1) = -k_l / (4 (l+1)(l+3)) makes Laplace's equation hold order by order. Truncating at l = L
leaves `laplace U = k_L g^(2L+2) Re[c* w^2 rho^L]`, which is O(r^(2L+2) g^(2L+2)). For an unrotated quad:

```
U = g (x^2 - y^2) - (g''/12)(x^4 - y^4) + (g''''/384)(x^2 + y^2)^2 (x^2 - y^2) - ...
```

* **Electric:** `phi = (gE/2) U(theta_p = alpha)`, `E = -grad phi`, with `gE = 2 kappa V0 / r0^2`. The body field
  is `E = gE (-x, y, 0)`. The longitudinal field is `Ez = -(gE/2)[g'(x^2 - y^2) - (g'''/12)(x^4 - y^4) + ...]`.
* **Magnetic:** `B = (G0/2) grad U(theta_p = alpha + 45 deg)`, with potential `psi = -(G0/2) U` so that
  `B = -grad psi`. The body field is `B = G0 (y, x, 0)`, and the fringe terms are
  `Bx = G y - (G''/12)(3x^2 y + y^3)`, `By = G x - (G''/12)(x^3 + 3 x y^2)`,
  `Bz = G' x y - (G'''/12) x y (x^2 + y^2)`, plus the next order.
* **Both kinds:** the field is a gradient, so **curl = 0 exactly**, and **div = 0 to the order kept**. The
  `order` parameter L keeps g ... g^(2L) in the transverse field and g' ... g^(2L+1) in the axial one; the default
  is 2. Every fringe term carries a total z-derivative, so the field integrated along a straight line is exactly the
  body quadrupole times L_eff = integral of g dz, at any radius and any order.
* **Only the m = 2 family:** for that reason a rotated quad is exactly `cos 2a * normal + sin 2a * skew`. For a BEM
  basis that identity holds only for its m = 2 part.

### Conventions

* **Units and components.** Metres, V/m, tesla; components (x, y, z); float64; points (N, 3) in, (N, 3) out (a
  (3,) point gives (1, 3)), like `Field`.
* **`alpha_deg`.** An active rotation of the quad about +z through its axis, counter-clockwise seen from +z. This
  is the convention of spyral_inflector's `rotate_quads` / `rotate_source_z`, and the BEM bases confirm it: the
  extracted field angle matches R + extra to within 0.03-0.4 deg (section 4.4).
* **Electrostatic poles.** +V0 on the +-x electrodes and -V0 on the +-y electrodes. The hyperbolic poles are
  x^2 - y^2 = r0^2, with phi = +-V0 on them. This is the layout of spyral_inflector's D<4i>, D<4i+1> (+V) and
  D<4i+2>, D<4i+3> (-V). V0 > 0 focuses a positive ion in x and defocuses it in y, whichever way the ion travels.
* **Magnetic poles.** On the 45 deg diagonals, 45 deg from the electrostatic electrodes for the same focusing
  planes. With G0 > 0 (By = G0 x on the x axis), the N poles sit at 135/315 deg and the S poles at 45/225 deg. This
  quad focuses a positive ion **moving along +z** in x; the force is -q v_z G0 x. Moving along -z, the same magnet
  defocuses x.
* **Equivalent strength.** An electrostatic quad with gE and a magnetic one with G0 = gE / v give the same
  k = q G0 / p = q gE / (p v). For H2+ at 68.4 keV (B rho = 0.0535 T m, v = 2.559e6 m/s), 6 to 8 kV on r0 = 18 mm
  corresponds to 14.5 to 19.3 T/m.
* **`gradient_factor`.** kappa is the real body gradient over the ideal 2 V0 / r0^2. For the HCHC hyperbolic quads
  (outer radius 40 mm), kappa = 0.993 from the fine-grid BEM.

### Frames (documentation only; PyPATools is frame-agnostic)

spyral_inflector tracks in the **deck** frame, where the beam travels along +z. Field maps arrive in the
**Baseline** (machine) frame: +z up, beam entering from +z. The deck frame is the mirror image z -> -z. Under that
mirror:

* **B is a pseudovector.** (Bx, By, Bz)(x, y, z) -> (-Bx, -By, +Bz)(x, y, -z). A magnetic quad keeps its body
  gradient magnitude, but **G0 flips sign**, z_c -> -z_c, and the entrance and exit edges swap. Both frames
  describe the same focusing, because v_z flips too.
* **E is a true vector.** (Ex, Ey, Ez) -> (Ex, Ey, -Ez). An electrostatic quad keeps V0; only z_c and the edges
  mirror.
* Both rules are pinned by `test_mirror_frame_rules`. **Give the quads in the deck frame** for spyral_inflector:
  z_c negative upstream of the inflector, G0 > 0 focusing x for the H2+ beam moving along +z.

## 3. Longitudinal profiles

### Enge edges

`E(s) = 1 / (1 + exp(a1 + a2 s + ... + an s^(n-1)))` (Enge 1964, 1967). Here s is the distance **outside** the
edge in units of the full aperture **D = 2 r0**, the COSY INFINITY convention (`scale='diameter'`; `'radius'` or a
length are also accepted). `g = E_in E_out` by default (`combine='product'`); `'sum'` gives E_in + E_out - 1.

* **Exact L_eff.** `EngeProfile(L_eff, z_c, ...)` computes each edge's effective field boundary (EFB), the point
  where a step holds the same area. It then solves for the edge separation so that the integral of g dz equals
  L_eff to 1e-9, also when the two fringes overlap. For quads about as long as their bore the separation differs
  from L_eff, and the peak of g stays below 1.
* **Exact derivatives.** g^(k) is computed as truncated Taylor series (differential-algebra style). The values are
  exact to rounding at any order and checked against the closed-form logistic.
* **Clamping.** Outside the first point where |P| reaches 40, the edge is clamped to exactly 0 or 1. This also
  catches a polynomial's far-field turn-over. Coefficients that never saturate raise an error.
* **Fitting.** `EngeProfile.fit(z, g, r0, n_coeffs=4, symmetric=False)` least-squares fits per-edge coefficients
  and a body amplitude (kappa). Soft constraints keep P rising over 4 D inside to 6 D outside, so a polynomial
  fitted to a finite z range cannot turn back beyond the data. The result is a normalized profile with
  EFB-referenced coefficients.

| preset (`ENGE_PRESETS`) | a1 ... | source |
|---|---|---|
| `cosy_quad` (**magnetic default**) | 0.296471, 4.533219, -2.270982, 1.068627, -0.036391, 0.022261 | COSY INFINITY's default quadrupole set (SLAC PEP quad). Makino, Berz & Johnstone, ICAP 2012; used by COSY/GIOS for electrostatic quads too |
| `s800_q2_entrance` / `_exit` | 0.0965371, 6.63297, -2.718, 10.9447, 1.64033, 0 / 0.235452, 6.60424, -3.42864, 4.38392, -0.573524, 0 | S800 Q II (same talk) |
| `lhc_hgq_lead` | -0.939436, 3.824163, 3.882214, 1.776737, 0.296383, 0.013670 | LHC high-gradient quad, lead end (same talk) |
| `hchc_equad` (**electric default**) | -0.015, 8.269, 0.352, 1.172 | **fitted here** to the BEM of the HCHC-1.5 doublet's first quad: 55 mm, r0 = 18 mm, plates 5 mm thick 5 mm from the pole ends, hole 17.5 mm. Symmetric fit; the two edges separately are (-0.007, 8.313, 0.159, 0.073) open side and (-0.024, 8.255, 0.585, 1.989) shared-plate side |

**Why the electric default is not a literature set.** No published electrostatic-quad Enge set could be verified;
COSY and GIOS reuse the magnetic default for e-quads. Against the BEM bases, plate-terminated e-quads have fringes
about 2x shorter than COSY's: a2 = 7.5 to 9 per D against 4.5. With COSY's set at the right L_eff, the field error
inside r < 10 mm is 4.5-6.4% rms instead of 0.3-1.2%, or 2.2% for the triplet's last quad (section 4.4). Pass `enge='cosy_quad'` for e-quads without
close grounded plates.

Fitted per-quad sets for both HCHC runs, with z_c, L_eff and kappa, are written by
`examples/analytic_quadrupole_vs_bem.py` to `examples/results/analytic_quadrupole_vs_bem/hchc_<run>_quads_fitted.json`,
in the `quadrupoles_from_spec` format (V0 = 3500 V, the basis unit).

**Rule of thumb (HCHC plates).** With holes of about r0, each plate end adds about 0.3 x the plate gap to the pole
length: d1 q1 +2.9 mm with 5 mm gaps; t1 q2 +2.2 mm with 4 mm gaps. The 23 mm entrance hole of t1 q1 adds about
3 mm more at that end.

### Tabulated profiles

`TabulatedProfile(z, g, sigma)` handles an on-axis profile from IBA, OPERA or COMSOL, or one extracted from a BEM
map. It convolves the piecewise-linear table with a Gaussian of width sigma (default: the node spacing). Every
derivative is then a sum of Hermite functions: analytic, smooth, and preserving the integral of g dz. The cost is
broadening by sigma in quadrature. On the BEM bases it was worse than the Enge fits (section 4.4), because one grid
step of smoothing is a lot for a 4 mm fringe.

### Where the series is valid

The series in r converges only up to the distance of g's nearest complex singularity. For an Enge edge that
distance is about pi D / a2: **1.39 r0 for `cosy_quad` and 0.76 r0 for `hchc_equad`**. Real fields have their
nearest singularities at the electrode edges, around r0. Inside r <= r0/2 the series converges fast. Towards r0 in
the steepest fringe, higher orders stop helping or diverge. Order 2 is the sensible default: order 3 was worse
than order 2 near the poles in the BEM comparison.

`r_max` (default None) returns zero field beyond a radius, mirroring a gridded map's fill value outside its domain.
Set it about one grid cell beyond r0 when sampling onto a large grid. Without it the +-100 mm BEM grid gets fields
up to 2e9 V/m inside the electrodes, where the series grows like r^(2L+1). `to_field` warns when the grid reaches
more than 1.25 r0 from the axis and no `r_max` is set.

## 4. Validation (CPU only)

pytest: `tests/test_analytic_quadrupole.py`, 33 tests, about 6 s. Scripts: `examples/analytic_quadrupole_triplet.py`,
`examples/analytic_quadrupole_paraxial.py`, and `examples/analytic_quadrupole_vs_bem.py` (the BEM pickles, read
once, read-only). Outputs go to the git-ignored `examples/results/`.

### 4.1 Maxwell residuals vs order

The table gives max (rms) of |div F| r0 / F_body(r0) = |div F| / G over 20000 random points in the triplet's first
quad, through its whole fringe range. **curl F = 0 to rounding at every order.**

| profile (L_eff) | region | L = 0 | L = 1 | L = 2 | L = 3 | L = 4 |
|---|---|---|---|---|---|---|
| electric, `hchc_equad` (44 mm) | r <= r0/2 | 2.0e-1 (4.4e-2) | 9.0e-2 (1.2e-2) | 3.6e-2 (3.5e-3) | 1.4e-2 (1.1e-3) | 5.5e-3 (3.7e-4) |
| | r <= 0.75 r0 | 4.6e-1 (1.0e-1) | 4.7e-1 (6.0e-2) | 4.1e-1 (4.0e-2) | 3.7e-1 (2.9e-2) | 3.4e-1 (2.2e-2) |
| | r <= r0 | 8.1e-1 (1.8e-1) | 1.5 (1.9e-1) | 2.3 (2.3e-1) | 3.5 (2.9e-1) | 5.6 (3.9e-1) |
| magnetic, `cosy_quad` (44 mm) | r <= r0/2 | 1.0e-1 (1.8e-2) | 1.6e-2 (1.8e-3) | 3.3e-3 (2.9e-4) | 5.8e-4 (4.1e-5) | 9.6e-5 (6.1e-6) |
| | r <= 0.75 r0 | 2.4e-1 (4.1e-2) | 8.0e-2 (9.3e-3) | 4.0e-2 (3.4e-3) | 1.6e-2 (1.1e-3) | 6.6e-3 (3.8e-4) |
| | r <= r0 | 4.3e-1 (7.5e-2) | 2.8e-1 (3.1e-2) | 2.4e-1 (2.0e-2) | 1.6e-1 (1.2e-2) | 1.1e-1 (7.2e-3) |

The maxima sit at the largest radius and in the steepest part of the fringe. The analytic Jacobian agrees with
central differences of the field to 1e-12, and -grad(potential) equals the field to 1e-11.

### 4.2 Integrals and the hard-edge limit

* For orders 0-3 and points out to 0.7 r0, the integral of B dz equals G0 L_eff (y, x, 0) and the integral of
  E dz equals gE L_eff (-x, y, 0), to < 1e-7 of G L r0. The integral of the axial component is 0.
* An Enge edge with a2 = 400 gives the pure quad G0 (y, x, 0) in the body to 1e-9. `HardEdgeProfile` gives it
  exactly, and zero outside.

### 4.3 Analytic vs gridded

The table is for the default e-quad profile (L_eff 45 mm), sampled and trilinearly interpolated, with 3000 random
points inside 0.6 r0 over the fringe range. Errors are relative to max |E|.

| grid step | max | rms |
|---|---|---|
| r0/4 = 4.5 mm | 5.1 % | 0.61 % |
| r0/8 = 2.25 mm | 1.2 % | 0.13 % |
| r0/16 = 1.1 mm | 0.35 % | 0.035 % |
| r0/32 = 0.56 mm | 0.09 % | 0.009 % |

The error is second order (the rms falls 4x per halving). The BEM maps, at 2.5 and 5 mm, have the same
interpolation error for these sharp fringes. For a quad region tracked on the GPU, about 1 mm keeps it at the
0.3 % level. The sampled triplet (1 mm grid, saved as a pickle and reloaded) reproduces the analytic field to
0.17 % max (0.03 % rms) and the potential to 4 V out of 2.2 kV. The 2.5 mm `.comsol` round trip gives 1.2 % max.

### 4.4 Electrostatic vs the BEM bases (HCHC-1.5)

The bases are quad i alone at +-3500 V, every other electrode grounded, deck frame, rotated by R plus an extra
16/24(/24) deg. They come from `E:\HCHC1.5\Results\final\d1\basis` (doublet: 5 mm plates, 5 mm gaps, 2.5 mm grid)
and `...\triplet\t1\basis` (triplet: 2 mm plates, 4 mm gaps, 5 mm grid).

For each quad, g(z) was extracted with a plane-by-plane multipole fit on the grid nodes inside r_fit:

* 2.5 mm grid: r_fit = 10 mm, m = 0, 1, 2 (r^2, r^4, r^6), 3, 4, 6.
* 5 mm grid: r_fit = 12.5 mm, m = 0, 1, 2 (r^2, r^4), 3, 4.

Then 4-coefficient asymmetric Enge edges and kappa were fitted to it. The analytic quad uses V0 = 3500 V,
alpha = R + extra (nominal, not fitted) and order 2. E is compared at the BEM nodes with r < 15 mm over the EFBs
+-1.5 r0, relative to the peak |E_BEM| there. The "kick" columns compare the transverse field integrated along every
grid line. The BEM-to-BEM noise floor is about 1.4 % of peak.

| quad | grid | kappa | L_eff [mm] (poles) | z_c - pole centre [mm] | field angle - nominal [deg] | dE, r<15 mm: max / rms | r<10 mm: max / rms | kick r<10 mm: max / rms | COSY set, same L_eff, r<10 mm | hard edge, r<10 mm |
|---|---|---|---|---|---|---|---|---|---|---|
| d1 q1 | 2.5 mm | 0.9933 | 57.93 (55.0) | -0.03 | -0.03 | 14.0 / 1.38 % | **1.9 / 0.26 %** | **0.39 / 0.19 %** | 15.6 / 4.86 % | 32.5 / 7.29 % |
| d1 q2 | 2.5 mm | 0.9923 | 74.97 (72.9) | -0.44 | -0.09 | 27.4 / 2.46 % | 6.6 / 0.89 % | 1.86 / 0.91 % | 14.8 / 4.52 % | 29.4 / 6.18 % |
| t1 q1 | 5 mm | 0.9978 | 44.31 (40.0) | -1.41 | -0.29 | 13.2 / 2.34 % | 4.8 / 0.85 % | 0.94 / 0.78 % | 20.2 / 5.65 % | 38.7 / 9.33 % |
| t1 q2 | 5 mm | 0.9807 | 42.21 (40.0) | -0.01 | -0.15 | 33.1 / 5.46 % | 4.6 / 1.19 % | 1.00 / 0.85 % | 15.9 / 5.69 % | 29.6 / 7.51 % |
| t1 q3 | 5 mm | 0.9750 | 34.50 (33.7) | -0.77 | -0.41 | 52.0 / 8.88 % | 13.2 / 2.23 % | 5.13 / 3.13 % | 17.5 / 6.36 % | 23.1 / 6.97 % |

What the table shows:

* **Inside the beam region (r < 10 mm) on the fine grid, the fitted model is at or below the BEM noise floor.**
  d1 q1 reaches 0.26 % rms and 1.9 % max, and its integrated kick 0.19 % rms / 0.39 % max. On the 5 mm triplet grid
  the comparison is limited by the BEM map itself: rms about 1 %, kicks about 1 %.
* **Large maxima at r < 15 mm** occur at the pole ends, 3 mm from the electrode corners. The plate holes and pole-end
  faces make local fields that no m = 2 series represents; see the bottom-right panels of
  `examples/results/analytic_quadrupole_vs_bem/*.png`.
* **The last quad of each line** (d1 q2, t1 q3) is terminated by the slotted inflector entrance aperture, with the
  housing and spiral electrodes beyond it. Its exit fringe carries up to 1.3 kV/m on axis (a dipole), an m = 0 lens
  term up to 4 % of the quad term, and a twist: the local field angle in t1 q3's exit fringe turns by 2-6 deg
  where the fringe is steep, and by up to 14 deg in its tail (g ~ 0.05). These are outside the model. Hence 0.9-2.2 % rms there, and 3-5 % in the kicks of t1 q3.
* **Order.** On the fine grid, order 0 doubles to quadruples the r < 15 mm rms error (5.4 % vs 1.4 % for d1 q1).
  Order 1 is close to order 2, and order 3 is no better and worse near the poles. **Order 2 is the default.**
* **Asymmetric vs symmetric edges.** d1 q1 drops from 0.51 % to 0.26 % rms (r < 10 mm) with asymmetric edges, and
  t1 q1 (entrance hole 23 mm vs 17.5 mm) from 3.0 % to 0.85 %. Fit the edges separately when the two ends differ.
* **Rotation convention.** The fitted field angle equals R + extra to within 0.03-0.09 deg on the fine grid and
  0.15-0.4 deg on the coarse one. The cos/sin superposition of the analytic normal and skew forms is exact at any
  angle, to rounding (2e-10 V/m).

### 4.5 Paraxial check (tracking)

H2+ at 68.4 keV, PyPATools' `Pusher('rk4_rel')`. Eight rays (+-0.1 mm, +-0.1 mrad in each plane) go through one
quad of each kind at k0 = 271 m^-2: V0 = 6 kV, r0 = 18 mm, and G0 = 14.5 T/m for the magnet. Each kind uses its
default profile. The comparison is against the linear soft-edge map of the same profile, the hard-edge thick lens
of the same L_eff, and that lens with first-order fringe matrices `[[1 + k I1, k I2], [0, 1 - k I1]]` at the EFBs,
where I1 and I2 are the first and second moments of g - h about each EFB.

| kind (Enge) | L_eff/r0 | f_x / f_y tracked [mm] | max abs(M_tracked - M_soft) | hard edge df/f (x / y) | hard + 1st-order fringe df/f (x / y) |
|---|---|---|---|---|---|
| electric (`hchc_equad`) | 1.0 | +210.4 / -200.1 | 8.9e-6 | -1.05 / +1.05 % | +0.30 / -0.31 % |
| | 2.0 | +110.3 / -95.6 | 2.6e-5 | -1.34 / +1.32 % | +0.24 / -0.27 % |
| | 3.0 | +79.5 / -59.3 | 4.6e-5 | -1.45 / +1.40 % | +0.16 / -0.21 % |
| | 6.0 | +63.1 / -20.9 | 1.2e-4 | -1.61 / +1.46 % | -0.01 / -0.15 % |
| magnetic (`cosy_quad`) | 1.0 | +215.5 / -195.5 | 1.6e-6 | -3.37 / +3.42 % | +1.10 / -1.05 % |
| | 2.0 | +114.0 / -92.6 | 6.3e-6 | -4.49 / +4.52 % | +0.99 / -1.00 % |
| | 3.0 | +82.4 / -57.4 | 1.2e-5 | -4.93 / +4.87 % | +0.67 / -0.80 % |
| | 6.0 | +65.8 / -20.1 | 3.7e-4 | -5.57 / +5.12 % | -0.00 / -0.57 % |

Matrix elements are in (m, rad). The full table, including L/r0 = 1.5 and 4, is in the JSON.

* Tracking through the 3D field reproduces the soft-edge linear map, which validates the field's linear content
  for both kinds.
* The hard-edge lens misses the focal length by 1-1.6 % for the short e-quad fringe and 3-6 % for COSY's longer
  one.
* First-order fringe matrices bring that to <= 0.3 % (electric) and <= 1.1 % (magnetic). What is left grows as the
  quads get shorter: overlapping fringes, and k0 lambda^2 terms beyond first order.

## 5. spyral_inflector

The repository was not edited. Below are the hooks it would need.

### (a) Analytic electrostatic bases in the superposition scans

`deck.superpose_basis(basis_dir, q1, a1, q2, a2, ...)` sums `ef_itp_spiral` with
`q_i / 3500 * (cos 2a_i Q_i + sin 2a_i Q_i^skew)`, after checking that every basis is on the spiral basis grid. For
analytic quads that identity is exact, so the normal and skew forms only need sampling once, on the spiral basis
grid:

```python
# proposed: deck.py
def analytic_quad_basis(spec, like, unit=3500.0, r_max=0.0205):
    """{'q1': Field, 'q1skew': Field, ...} on like's grid from a fitted quad spec (deck frame; the spec's alpha_deg
    is the basis angle R + extra, as for the BEM bases). r_max: zero beyond r0 + one 2.5 mm cell."""
    from PyPATools.field import quadrupoles_from_spec
    out = {}
    for i, q in enumerate(quadrupoles_from_spec(spec)):
        q = q.copy(r_max=r_max)
        out["q{}".format(i + 1)] = q.normal_form(unit).to_field(like=like, include_potential=False)
        out["q{}skew".format(i + 1)] = q.skew_form(unit).to_field(like=like, include_potential=False)
    return out

# in superpose_basis(..., analytic=None): load only "spiral" from basis_dir, then
#     basis.update(analytic_quad_basis(analytic, basis["spiral"]))
# and use the existing non-rotatable (cos/sin) branch. Nothing else changes.
```

* **The spec.** For d1 and t1 it is written by the BEM script: `hchc_d1_quads_fitted.json` /
  `hchc_t1_quads_fitted.json` (z_c, L_eff, asymmetric edges, kappa, alpha = R + extra). For a new geometry, either
  scale the `hchc_equad` preset with L_eff ~ L_pole + 0.3 (gap_in + gap_out), or fit one BEM basis per plate
  geometry and reuse it.
* **No-code-change alternative.** Write the sampled Fields as `ef_itp_q<i>.pickle` / `ef_itp_q<i>skew.pickle` next
  to a copy of `ef_itp_spiral.pickle` in a new basis directory, and point `superpose_basis` at it. Do not mark it
  `rotatable`: resampling a rotation is less exact than the cos/sin identity here.
* **Accuracy.** The analytic bases are trilinearly interpolated on the same 2.5/5 mm grid as the BEM ones, so they
  inherit the same interpolation error (section 4.3). Compared to the BEM bases they lose the non-quadrupole content
  of the last quad's exit (dipole, m = 0 term, twist; section 4.4). They gain arbitrary length, angle and offset
  without a BEM solve, a smooth field without BEM noise, and an exact potential (`include_potential=True`).
* **Particle energies off axis.** For particles started inside a quad field, the potential gives the kinetic energy
  offset T = T0 - q phi(x, y, z). The quads' potential vanishes on axis, so the design energy is unaffected.

### (b) A magnetic triplet in the HCHC-1.5 B map

```python
from PyPATools.field import Field, quadrupoles_from_spec
from spyral_inflector.tracking.deck import load_bfield

bmap = load_bfield(path)                          # deck frame (Baseline maps are mirrored at load)
quads = [q.copy(r_max=0.022) for q in quadrupoles_from_spec(magnetic_spec)]   # deck frame: z_c < 0, G0 > 0
                                                                              # focuses x for H2+ along +z
b_cpu = bmap + sum(quads)                         # CPU tracking: analytic quads on top of the map
qgrid = sum(quads).to_field(like=bmap)            # GPU / fused trilinear path: one grid
b_gpu = Field.from_arrays(grid=bmap.grid, label="B map + magnetic triplet", interpolator_backend="numba",
                          values={c: bmap.scaling * bmap.grid_values[c] + qgrid.grid_values[c] for c in "xyz"})
```

* **Specifying the magnets.** A magnet specified in the Baseline frame has the opposite sign of G0 and the mirrored
  z_c (section 2). For the same optics as an electrostatic quad of the same r0, use G0 = gE / v, with the same
  alpha; the 45 deg pole offset is built in.
* **Grid resolution.** The map's grid must resolve the quad fringe; the `cosy_quad` fringe length is about
  D / 4.5 = 8 mm. If it does not, sample the quads onto a finer sub-grid, which needs a two-grid path in the
  tracker.
* **Not modelled.** The yoke bore (iron at r = 49 mm, a magnetic mirror that shortens the quads' fringes) and
  saturation in the 0.05-0.35 T axial background, see section 6.

## 6. What remains approximate

1. **Only the quadrupole family.** There are no m = 6, 10 pole-shape harmonics, no m = 0 lens or m = 1 dipole
   terms from non-axisymmetric surroundings, and no field twist along z. In the HCHC bases these matter at the last
   quad's exit (section 4.4).
2. **Truncated series.** div F is not 0 at O(r^(2L+2)), and the series has a finite radius of convergence (about
   pi D / a2; section 3). Near the poles (r > ~0.7 r0) in the fringe, errors of 10-50 % against the BEM are
   expected; the beam core is fine.
3. **Profiles.** Enge fits to the 5 mm triplet grid are limited by that grid: kappa and the edge shape are
   uncertain at the ~1 % level, and kappa = 0.975-0.998 there against 0.993 on the 2.5 mm grid. The electric
   default preset comes from one fine-grid quad. Re-fit for other plate gaps or hole radii.
4. **Superposition.** For electrostatics superposition is exact, because each BEM basis already contains the
   grounded neighbours and fits are per basis. For magnets it neglects iron interactions: quad to quad, quad to
   yoke, saturation, and the cyclotron background bending the quads' flux.
5. **Linear optics helpers.** `fringe_corrected_matrix` is first order in k0 x (fringe moments). It assumes the
   fringes do not overlap and that k0 lambda^2 << 1, which costs up to about 1 % in focal length for the shortest
   quads.
6. **Gridded fields.** Trilinear interpolation error is second order in the step (section 4.3). The sampled
   potential is interpolated too (about 4 V at 1 mm), while the analytic potential is exact.

## 7. References

* H. A. Enge, "Effect of extended fringing fields on ion-focusing properties of deflecting magnets",
  Rev. Sci. Instrum. 35 (1964) 278; H. A. Enge, "Deflecting magnets", in *Focusing of Charged Particles*, vol. 2,
  A. Septier (ed.), Academic Press (1967) 203.
* H. Wollnik, *Optics of Charged Particles*, Academic Press (1987): quadrupole fringing fields, electrostatic vs
  magnetic quadrupoles.
* M. Venturini and A. J. Dragt, "Accurate computation of transfer maps from magnetic field data",
  Nucl. Instrum. Methods A 427 (1999) 387: generalized gradients.
* R. Baartman, "Intrinsic third order aberrations in electrostatic and magnetic quadrupoles", Proc. PAC 1997, 1415
  (arXiv:1508.00058); R. Baartman, "Quadrupoles, to third order", arXiv:1508.01576.
* K. Makino, M. Berz, C. Johnstone, "Nonlinear, nonscaling CW FFAG design and modelling using map methods", ICAP
  2012 (talk THADC3): the Enge form with D = full aperture, and the SLAC-PEP / S800 / LHC-HGQ quadrupole sets. The
  SLAC-PEP set is COSY INFINITY's default quadrupole fringe; see e.g. arXiv:1503.02061 / arXiv:1511.00710.
* R. Baartman, TRI-DN-02-8, "Improving the Understanding of CERN ISOLDE Optics" (2002), and a 2006 note
  (Relax3d.txt) on electrostatic-quad fringes and GIOS defaults. Cited from the search index only: the TRIUMF server
  refused access, so these were not used as a preset.
