"""Field pickles must load under any SciPy version, not only under the one that wrote them (InterpolatorUnpickler).

save_pickle stores the interpolators themselves. RegularGridInterpolator objects (the 'scipy' backend, and every file
from before 2026) are pickled with attributes and module names that differ between SciPy versions. The tests imitate
such files: classes with the module, name and attributes of the old version are pickled in place of the real ones.

Run: python tests/test_field_pickle.py   (or via pytest)
"""

import os
import pickle
import sys
import types

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import spsolve

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from PyPATools.field import Field  # noqa: E402

# What the pickle of a linear RegularGridInterpolator holds, by SciPy version: the module of the class, the names of its
# grid and values, and its attributes besides these, method, bounds_error and fill_value. _asarray used to be a function
# (given here by its module).
RGI = "scipy.interpolate._rgi"
LAYOUTS = {
    "1.7": ("scipy.interpolate.interpolate", "grid", "values", {}),
    "1.8": ("scipy.interpolate._interpolate", "grid", "values", {}),
    "1.14": (RGI, "grid", "values", {"_descending_dimensions": ()}),
    "1.16": (RGI, "grid", "values", {"_descending_dimensions": (), "_spline": None}),
    "1.17": (RGI, "_grid", "_values", {"_descending_dimensions": (), "_spline": None,
                                       "_asarray": "scipy._lib.array_api_compat.numpy._aliases"}),
    "1.18": (RGI, "_grid", "_values", {"_descending_dimensions": (), "_spline": None,
                                       "_asarray": "scipy._external.array_api_compat.numpy._aliases"}),
    "2.0": (RGI, "_grid", "_values", {"_descending_dimensions": (), "_spline": None,
                                      "_asarray": np.empty(0, dtype=bool)}),
}

AXES = {"x": np.linspace(-0.1, 0.1, 5), "y": np.linspace(-0.2, 0.1, 4), "z": np.array([0.0, 0.1, 0.3, 0.6])}
SPATIAL = {1: "z", 2: "xy", 3: "xyz"}
INSIDE = np.array([[0.03, -0.11, 0.05], [-0.08, 0.02, 0.45], [0.1, 0.1, 0.6]])
OUTSIDE = np.array([[0.2, 0.3, 0.7], [-0.2, -0.3, -0.1]])


def exact_field(pts, dim):
    """Linear in the coordinates of a dim-D map, so that linear interpolation has no error."""
    x, y, z = (pts[:, i] * (c in SPATIAL[dim]) for i, c in enumerate("xyz"))
    return np.column_stack([1.0 + 2.0 * x - 3.0 * z, y - 0.5 * x, 4.0 * z + y])


def nodal_values(dim):
    mesh = np.meshgrid(*[AXES[c] if c in SPATIAL[dim] else [0.0] for c in "xyz"], indexing="ij")
    values = exact_field(np.column_stack([m.ravel() for m in mesh]), dim)
    return {c: values[:, i].reshape([len(AXES[a]) for a in SPATIAL[dim]]) for i, c in enumerate("xyz")}


def stand_in(patch, module, name):
    """A class that pickle refers to as module.name, as long as the patch lasts."""
    cls = type(name, (), {"__module__": module})
    patch.setitem(sys.modules, module, types.ModuleType(module))
    setattr(sys.modules[module], name, cls)
    return cls


def write_old_pickle(filename, scipy_version, dim, monkeypatch, options=None):
    """What Field.save_pickle left under that SciPy version, without the raw arrays (which it stores since 2026-07)."""
    module, grid, values, others = LAYOUTS[scipy_version]
    with monkeypatch.context() as patch:
        interpolator = stand_in(patch, module, "RegularGridInterpolator")
        others = {k: stand_in(patch, v, "asarray") if isinstance(v, str) else v for k, v in others.items()}
        field = {}
        for c, v in nodal_values(dim).items():
            method, fill_value = options[c] if options else ("linear", 0.0)
            field[c] = interpolator()
            field[c].__dict__.update({"method": method, "bounds_error": False, "fill_value": fill_value,
                                      grid: tuple(AXES[a] for a in SPATIAL[dim]), values: v}, **others)
        with open(filename, "wb") as f:
            pickle.dump({"_label": "old", "_dim": dim, "_scaling": 1.25, "_field": field, "_unit_scale": 1.0,
                         "_metadata": {}}, f)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("scipy_version", LAYOUTS)
def test_pickle_from_another_scipy_version(tmp_path, monkeypatch, scipy_version, dim):
    fn = str(tmp_path / "old.pickle")
    write_old_pickle(fn, scipy_version, dim, monkeypatch)
    f = Field.from_file(fn)
    np.testing.assert_allclose(f(INSIDE), 1.25 * exact_field(INSIDE, dim), rtol=1e-12, atol=1e-15)
    np.testing.assert_array_equal(f(OUTSIDE), 0.0)
    # an ordinary interpolator again: save() finds its grid, and pickle.load can read a new pickle
    assert type(f._field["x"]) is RegularGridInterpolator
    np.testing.assert_array_equal(f._field["x"].grid[-1], AXES[SPATIAL[dim][-1]])
    f.save(fn)
    with open(fn, "rb") as file:
        field = pickle.load(file)["_field"]
    np.testing.assert_array_equal(Field(dim=dim, field=field, scaling=1.25)(INSIDE), f(INSIDE))


@pytest.mark.parametrize("scipy_version", LAYOUTS)
def test_method_and_fill_value_survive(tmp_path, monkeypatch, scipy_version):
    options = {"x": ("nearest", -7.0), "y": ("linear", None), "z": ("linear", np.nan)}      # None extrapolates
    f = Field(dim=3, field={c: RegularGridInterpolator(tuple(AXES.values()), v, method=options[c][0],
                                                       bounds_error=False, fill_value=options[c][1])
                            for c, v in nodal_values(3).items()}, scaling=1.25)
    fn = str(tmp_path / "old.pickle")
    write_old_pickle(fn, scipy_version, 3, monkeypatch, options)
    Field.from_file(fn).save(fn)  # from here on a pickle of the installed SciPy
    g = Field.from_file(fn)
    np.testing.assert_array_equal(g(INSIDE), f(INSIDE))
    np.testing.assert_array_equal(g(OUTSIDE), f(OUTSIDE))


@pytest.mark.parametrize("method", ["slinear", "cubic", "quintic"])
def test_spline_is_not_solved_again(tmp_path, method):
    """The default solver of SciPy 1.13 to 1.18 has an absolute tolerance of 1e-6 and turns these values into zero."""
    pytest.importorskip("scipy", minversion="1.13")  # the first version with the solver option
    z = np.linspace(0.0, 0.6, 7)
    spline = RegularGridInterpolator((z,), 1e-8 * (1.0 + z), method, bounds_error=False, fill_value=0.0, solver=spsolve)
    fn = str(tmp_path / "f.pickle")
    Field(dim=1, field=dict.fromkeys("xyz", spline)).save(fn)
    np.testing.assert_allclose(Field.from_file(fn)(INSIDE)[:, 0], 1e-8 * (1.0 + INSIDE[:, 2]), rtol=1e-12)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
