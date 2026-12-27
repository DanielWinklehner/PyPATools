"""Which cells PyAMGPoissonSolver takes as metal.

Until 2026-12-27 a cell was metal if ANY of its six axis-aligned rays crossed the
electrode surfaces an odd number of times. The GPU ray caster steps 0.1 mm past every
hit, so it counts two crossings closer than that as one. Behind such a spot every free
cell on the ray's line was marked: a grounded wire through empty space, sometimes next
to the beam. And because the counts add up over the electrodes, a cell inside two
overlapping bodies had even counts and was left free.

The rule is now the winding number of each electrode's closed surface around the cell
centre (config.metal_test = 'winding'). The old rule stays available as 'any_ray'.

The geometry here is made of axis-aligned boxes, so the true set of metal cells is known
exactly. _BoxElectrodes repeats the ray caster's counting, step included; the last test
runs py_electrodes' own ray caster on the same geometry. No test needs a GPU.

Run: python tests/test_poisson_metal_cells.py   (or via pytest)
"""

import logging
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# See conftest.py: py_electrodes initialises MPI on import, which these tests do not need.
if os.environ.get("PYPATOOLS_TEST_ALLOW_MPI", "0") != "1" and "mpi4py" not in sys.modules:
    sys.modules["mpi4py"] = None

try:
    from PyPATools import poisson_amg as amg
except ImportError:                                                       # pragma: no cover
    amg = None

MM = 1.0e-3
N, L = 20, 40 * MM                          # 2 mm cells, centres at odd millimetres
RAY_STEP = 1.0e-4                           # py_electrodes: the ray restarts this far behind every hit

# One electrode of two blocks with a 0.06 mm slit between them (x = -5.10 .. -5.04 mm)
SLIT = [((-14.0, -8.0, -8.0), (-5.10, 8.0, 8.0)), ((-5.04, -8.0, -8.0), (6.0, 8.0, 8.0))]


def _box_mesh(lo, hi, inward=False):
    """8 vertices (m), 12 triangles, normals outward (or inward, for the wall of a cavity)."""
    corners = np.array([[(hi if (i >> k) & 1 else lo)[k] for k in range(3)] for i in range(8)]) * MM
    faces = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6],        # z low, z high
                      [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],        # y low, y high
                      [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])       # x low, x high
    return corners, faces[:, ::-1] if inward else faces


def _merge(meshes):
    vertices, faces, n = [], [], 0
    for v, f in meshes:
        vertices.append(v)
        faces.append(f + n)
        n += len(v)
    return np.concatenate(vertices), np.concatenate(faces)


class _BoxElectrodes(object):
    """Stand-in for PyElectrodeAssembly. ``bodies``: {name: list of (lo, hi) boxes in mm}, the boxes of one electrode
    disjoint or nested (a nested box is a cavity). Rays are counted as py_electrodes counts them on the GPU: electrode
    by electrode, restarting RAY_STEP behind every hit."""

    def __init__(self, bodies, drop_faces=0):
        self.bodies = bodies
        self.electrodes = {}
        for i, (name, boxes) in enumerate(bodies.items()):
            v, f = _merge([_box_mesh(*b, inward=self._is_cavity(b, boxes)) for b in boxes])
            mesh = SimpleNamespace(vertices=v, faces=f[drop_faces:])
            self.electrodes[i] = SimpleNamespace(name=name, _get_trimesh=lambda mesh=mesh: mesh)

    @staticmethod
    def _is_cavity(box, boxes):
        return any(b is not box and np.all(np.array(b[0]) < box[0]) and np.all(np.array(b[1]) > box[1]) for b in boxes)

    def compute_axis_aligned_surface_intersections(self, mesh_nodes, axes="all", use_gpu=None, chunk_size=None):
        dist = np.full((len(mesh_nodes), 6), 1.0e30, dtype=np.float32)
        hits = np.zeros((len(mesh_nodes), 6), dtype=np.int32)
        for boxes in self.bodies.values():
            for d in range(6):
                axis, sign = d // 2, 1.0 - 2.0 * (d % 2)
                t = np.full((len(mesh_nodes), 2 * len(boxes)), np.inf)
                for k, (lo, hi) in enumerate(boxes):
                    lo, hi = np.array(lo) * MM, np.array(hi) * MM
                    side = [a for a in range(3) if a != axis]
                    meets = np.all((mesh_nodes[:, side] > lo[side]) & (mesh_nodes[:, side] < hi[side]), axis=1)
                    for m, plane in enumerate((lo[axis], hi[axis])):
                        s = sign * (plane - mesh_nodes[:, axis])
                        t[:, 2 * k + m] = np.where(meets & (s > 0.0), s, np.inf)
                t.sort(axis=1)
                last = np.full(len(mesh_nodes), -np.inf)
                for col in t.T:
                    seen = np.isfinite(col) & (col > last + RAY_STEP)
                    hits[seen, d] += 1
                    last[seen] = col[seen]
                dist[:, d] = np.minimum(dist[:, d], t[:, 0])
        return dist, hits


def _solver(assembly, **kwargs):
    if amg is None:
        raise unittest.SkipTest("poisson_amg requires pyamg and py_electrodes")
    return amg.PyAMGPoissonSolver(
        amg.PyAMGSolverConfig(domain_extent=(L, L, L), mesh_cells=(N, N, N), use_gpu=False, **kwargs), assembly)


def _metal(solver):
    return solver.cell_type == amg.CellType.CONDUCTOR


def _in_boxes(solver, boxes):
    x = solver.mesh_nodes / MM
    return np.any([np.all((x > lo) & (x < hi), axis=1) for lo, hi in boxes], axis=0)


def _slit_shadow(solver):
    """The free cells in front of and behind the slit, along x."""
    x = solver.mesh_nodes / MM
    return np.all(np.abs(x[:, 1:]) < 8.0, axis=1) & ~_in_boxes(solver, SLIT)


# ============================================================================
# The fault
# ============================================================================
def test_a_missed_crossing_marks_no_free_cell():
    """Fails with the old rule, which turns the slit's whole shadow into metal."""
    solver = _solver(_BoxElectrodes({"slit": SLIT}))
    metal, true = _metal(solver), _in_boxes(solver, SLIT)
    assert true.sum() == 10 * 8 * 8                                       # the geometry is what it should be
    assert np.array_equal(metal, true), (int((metal & ~true).sum()), int((true & ~metal).sum()))


def test_the_field_reaches_the_cells_behind_the_slit():
    """What the fault did to the field: the potential of a charge in the shadow was zero in its own cell."""
    solver = _solver(_BoxElectrodes({"slit": SLIT}))
    phi, _ = solver.solve(np.array([[13.0, 1.0, 1.0]]) * MM, np.array([1.0e-12]))
    assert phi[16, 10, 10] == phi.max() > 0.0


def test_the_old_rule_is_still_there():
    """config.metal_test = 'any_ray' gives the old marking, fault included, to reproduce older runs."""
    solver = _solver(_BoxElectrodes({"slit": SLIT}), metal_test="any_ray")
    true, shadow = _in_boxes(solver, SLIT), _slit_shadow(solver)
    assert shadow.sum() > 0
    assert np.array_equal(_metal(solver), true | shadow)


# ============================================================================
# Other geometry
# ============================================================================
def test_overlapping_bodies_are_metal():
    """Two electrodes that overlap: the counts add up to even numbers there, so the old rule left the overlap free."""
    a, b = ((-10.0, -8.0, -8.0), (4.0, 8.0, 8.0)), ((-4.0, -6.0, -6.0), (10.0, 6.0, 6.0))
    assembly = _BoxElectrodes({"a": [a], "b": [b]})
    solver = _solver(assembly)
    assert np.array_equal(_metal(solver), _in_boxes(solver, [a, b]))
    overlap = _in_boxes(solver, [a]) & _in_boxes(solver, [b])
    assert solver.metal_report["n_in_several_bodies"] == int(overlap.sum()) > 0
    old = _solver(assembly, metal_test="any_ray")
    assert np.any(_in_boxes(old, [a, b]) & ~_metal(old))


def test_a_cavity_is_free():
    shell, cavity = ((-12.0, -12.0, -12.0), (12.0, 12.0, 12.0)), ((-8.0, -8.0, -8.0), (8.0, 8.0, 8.0))
    solver = _solver(_BoxElectrodes({"shell": [shell, cavity]}))
    assert np.array_equal(_metal(solver), _in_boxes(solver, [shell]) & ~_in_boxes(solver, [cavity]))


def test_winding_number_of_a_turned_box():
    """Random points against a box in a general position, both orientations of its surface."""
    if amg is None:
        raise unittest.SkipTest("poisson_amg requires pyamg and py_electrodes")
    rng = np.random.default_rng(3)
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    lo, hi = np.array([-9.0, -3.0, -5.0]), np.array([4.0, 6.0, 7.0])
    points = rng.uniform(-14.0, 14.0, size=(4000, 3))
    inside = np.all((points > lo) & (points < hi), axis=1)
    for inward in (False, True):
        v, f = _box_mesh(lo, hi, inward)
        v = v @ turn.T
        w = amg.winding_numbers((points * MM) @ turn.T, *(v[f[:, k]] for k in range(3)))
        assert np.allclose(w, (-1.0 if inward else 1.0) * inside, atol=1e-9)
        assert amg.count_open_edges(v, f) == 0


# ============================================================================
# What the rule cannot judge is said, not hidden
# ============================================================================
def test_an_open_surface_is_reported():
    assembly = _BoxElectrodes({"torn": [((-9.5, -9.5, -9.5), (9.5, 9.5, 9.5))]}, drop_faces=1)
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logging.getLogger().addHandler(handler)
    try:
        solver = _solver(assembly)
    finally:
        logging.getLogger().removeHandler(handler)
    assert solver.metal_report["open_bodies"] == {"torn": 3}
    assert any("torn" in r.getMessage() for r in records)


def test_an_assembly_without_triangles_is_judged_by_its_counts():
    box = ((-6.0, -6.0, -6.0), (6.0, 6.0, 6.0))
    assembly = _BoxElectrodes({"box": [box]})
    del assembly.electrodes
    solver = _solver(assembly)
    assert np.array_equal(_metal(solver), _in_boxes(solver, [box]))
    assert solver.metal_report["test"].startswith("any_ray")


def test_an_unknown_rule_is_refused():
    try:
        _solver(_BoxElectrodes({"slit": SLIT}), metal_test="majority")
    except ValueError:
        return
    raise AssertionError("metal_test='majority' was accepted")


# ============================================================================
# py_electrodes' own ray caster
# ============================================================================
def test_with_the_ray_caster_of_py_electrodes():
    """The slit once more, meshed by gmsh and counted by py_electrodes' Warp kernel (on the CPU if there is no GPU):
    the kernel does miss the crossing, and the marking is right all the same."""
    if amg is None:
        raise unittest.SkipTest("poisson_amg requires pyamg and py_electrodes")
    try:
        import gmsh  # noqa: F401
        import trimesh  # noqa: F401
        import warp  # noqa: F401
        from py_electrodes.py_electrodes import PyElectrode, PyElectrodeAssembly
    except ImportError as exc:
        raise unittest.SkipTest(f"needs gmsh, trimesh and warp: {exc}")

    boxes = "\n".join("Box({}) = {{{}}};".format(
        i + 1, ", ".join(repr(float(x * MM)) for x in (*lo, *np.subtract(hi, lo)))) for i, (lo, hi) in enumerate(SLIT))
    electrode = PyElectrode(name="slit", geo_str='SetFactory("OpenCASCADE");\n' + boxes + "\n")
    electrode.generate_mesh(brep_h=0.004)
    assembly = PyElectrodeAssembly(name="test")
    assembly.add_electrode(electrode)

    rays = assembly.compute_axis_aligned_surface_intersections
    assembly.compute_axis_aligned_surface_intersections = \
        lambda nodes, axes="all", use_gpu=None: rays(nodes, use_gpu=True)

    solver = _solver(assembly)
    assert np.array_equal(_metal(solver), _in_boxes(solver, SLIT))
    assert solver.metal_report["open_bodies"] == {}
    assert solver.metal_report["any_ray_false"] >= 0.9 * _slit_shadow(solver).sum()


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        try:
            fn()
            print("[ok]   {}".format(name))
        except unittest.SkipTest as exc:
            print("[skip] {}: {}".format(name, exc))
        except AssertionError as exc:
            print("[FAIL] {}: {}".format(name, exc))
            fails += 1
    sys.exit(1 if fails else 0)
