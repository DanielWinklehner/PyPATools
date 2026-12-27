"""
field.py - Electromagnetic Field Interpolation for Particle Tracking

Provides Field class for loading, interpolating, and manipulating EM fields
from various file formats used in accelerator simulations.

Author: Refactored for PyPATools cyclotron design suite
"""

import numpy as np
from .field_src.field_loaders import (load_aima_agora, load_comsol, load_h5part,
                                      load_opal_midplane, load_opera_table, load_vtu)
from .field_src.field_writers import write_comsol
import h5py
import numbers
import pickle
import os
from typing import Optional, Union, Tuple, Dict, List
from abc import ABC, abstractmethod
from .field_src.interpolators import InterpolatorUnpickler, get_interpolator, interp3d_components

try:
    from numba import njit, prange

    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    # Create dummy decorator
    def njit(*args, **kwargs):
        def decorator(func):
            return func

        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator

    def prange(*args, **kwargs):
        return range(*args, **kwargs)

try:
    import openpmd_api as io  # noqa: F401

    HAS_OPENPMD = True
except ImportError:
    HAS_OPENPMD = False

# ============================================================================
# Constants and Lookup Tables
# ============================================================================

UNIT_SCALES = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "Tesla": 1.0,
    "T": 1.0,
    "Gauss": 1e-4,
    "kGauss": 0.1,
    "V/m": 1.0,
    "V/cm": 100.0,
    "V/mm": 1000.0,
}


# ============================================================================
# Field Base Classes
# ============================================================================

class FieldBase(ABC):
    """Abstract base class for all field types.

    Subclasses implement ``__call__`` ((M, 3) points -> (M, 3) components). The base class supplies the field
    algebra (``+``, ``-``, ``*``, unary ``-``, ``sum([...])`` -> CompositeField / ScaledField), sampling onto a
    regular grid (``to_field``) and two optional queries, ``gradient`` (Jacobian) and ``potential`` (scalar
    potential), which raise NotImplementedError where a field type has none.
    """

    @abstractmethod
    def __call__(self, pts: np.ndarray) -> np.ndarray:
        """
        Evaluate field at points.

        Parameters
        ----------
        pts : np.ndarray
            Points to evaluate, shape (M, 3)

        Returns
        -------
        field_values : np.ndarray(M, 3)
            Field components [Fx, Fy, Fz] at each point
        """
        pass

    def gradient(self, pts: np.ndarray) -> np.ndarray:
        """
        Compute field gradient (optional, not all fields support this)

        Returns
        -------
        grad : np.ndarray
            Gradient tensor, shape (N, 3, 3) - grad[i,j,k] = d(F_j)/d(x_k)
        """
        raise NotImplementedError("Gradient not implemented for this field type")

    def potential(self, pts: np.ndarray) -> np.ndarray:
        """
        Scalar potential at points (optional, not all fields have one).

        Convention: field = -grad(potential). For an electric field that is the electrostatic potential phi [V];
        a magnetic field in a current-free region may expose its magnetic scalar potential [T m] the same way.

        Returns
        -------
        phi : np.ndarray(M,)
        """
        raise NotImplementedError("Potential not implemented for this field type")

    # ========================================================================
    # Field Algebra
    # ========================================================================
    # 2026-10-15: moved up from Field so that every FieldBase composes (analytic fields, CompositeField,
    # ScaledField), not only gridded maps. Semantics unchanged: a number adds a constant offset to every component.

    def __add__(self, other):
        """Add two fields"""
        if isinstance(other, numbers.Real):
            return ScaledField(self, offset=other)
        return CompositeField([self, other], [1.0, 1.0])

    def __radd__(self, other):
        """number + field, and sum([f1, f2, ...]), which starts from 0"""
        if isinstance(other, numbers.Real):
            return self if other == 0 else ScaledField(self, offset=other)
        return CompositeField([other, self], [1.0, 1.0])

    def __mul__(self, scalar: float):
        """Scale field by constant"""
        return ScaledField(self, scale=scalar)

    def __rmul__(self, scalar: float):
        """Scale field by constant (reverse)"""
        return self.__mul__(scalar)

    def __neg__(self):
        return ScaledField(self, scale=-1.0)

    def __sub__(self, other):
        """Subtract fields"""
        if isinstance(other, numbers.Real):
            return ScaledField(self, offset=-other)
        return CompositeField([self, other], [1.0, -1.0])

    def __rsub__(self, other):
        """number - field"""
        if isinstance(other, numbers.Real):
            return ScaledField(self, scale=-1.0, offset=other)
        return CompositeField([other, self], [1.0, -1.0])

    # ========================================================================
    # Sampling onto a regular grid
    # ========================================================================

    def to_field(self, like=None, *, x=None, y=None, z=None, bounds=None, spacing=None,
                 include_potential: Optional[bool] = None, label: Optional[str] = None,
                 chunk: int = 262144, **field_kwargs) -> 'Field':
        """
        Sample this field onto a regular grid and return it as a gridded ``Field``.

        The grid is, in order of precedence:

        * ``x``, ``y``, ``z``: explicit, increasing 1D axes [m] (all three);
        * ``like``: the axes of another gridded Field (``like.grid``), cut down to the nodes inside ``bounds`` if
          given -- a node-aligned sub-grid, so the result adds to ``like`` node by node through ``grid_values``;
        * ``bounds`` = ((xmin, xmax), (ymin, ymax), (zmin, zmax)) [m] with ``spacing`` [m] (scalar or (dx, dy, dz)):
          each axis is linspace(min, max, round((max - min) / d) + 1).

        Axes of length 1 are allowed in the patterns Field itself supports: z alone (a 2D (x, y) map) or x and y
        (a 1D map along z).

        The result is a plain ``Field`` built by ``Field.from_arrays``: it interpolates with the usual backends,
        saves and loads with ``save`` / ``from_file`` like any map, and its ``metadata`` records the field type and
        the source. ``include_potential`` also samples ``self.potential`` onto the same nodes (kept with the Field,
        see ``Field.potential``); None = whenever this field has a potential. ``field_kwargs`` go to the Field
        constructor (method, interpolator_backend, ...).
        """
        axes = _sampling_axes(like, x, y, z, bounds, spacing)
        shape = tuple(len(a) for a in axes)
        n_nodes = int(np.prod(shape))
        spatial = [i for i, n in enumerate(shape) if n > 1]
        if spatial not in ([0, 1, 2], [0, 1], [2]):
            raise ValueError(f"Grid shape {shape}: Field supports 3D (x, y, z), 2D (x, y; one z node) or "
                             f"1D (z; one x and one y node) maps only")
        values = np.empty((n_nodes, 3))
        pot = np.empty(n_nodes) if include_potential is not False else None
        for i0 in range(0, n_nodes, int(chunk)):
            idx = np.unravel_index(np.arange(i0, min(i0 + int(chunk), n_nodes)), shape)
            pts = np.column_stack([axes[d][idx[d]] for d in range(3)])
            values[i0:i0 + len(pts)] = np.asarray(self(pts), dtype=float).reshape(len(pts), 3)
            if pot is not None:
                try:
                    pot[i0:i0 + len(pts)] = np.asarray(self.potential(pts), dtype=float).reshape(len(pts))
                except NotImplementedError:
                    if include_potential:
                        raise
                    pot = None
        out_shape = tuple(shape[i] for i in spatial)
        vals = {c: values[:, i].reshape(out_shape) for i, c in enumerate("xyz")}
        grid = {c: np.asarray(a, dtype=float) for c, a in zip("xyz", axes)}
        field = Field.from_arrays(grid=grid, values=vals,
                                  potential=None if pot is None else pot.reshape(out_shape),
                                  label=label or "{} (sampled)".format(getattr(self, "label", type(self).__name__)),
                                  **field_kwargs)
        metadata = {"source": type(self).__name__, "sampled_from": str(self)}
        ftype = getattr(self, "field_type", None)
        if ftype is not None:
            metadata["field_type"] = ftype
        describe = getattr(self, "to_dict", None)
        if callable(describe):
            try:
                metadata["description"] = describe()
            except Exception:  # a description is a convenience; never fail the sampling over it
                pass
        field._metadata.update(metadata)
        return field


class Field(FieldBase):
    """
    Electromagnetic field interpolation class.

    Supports 0D (constant), 1D, 2D, and 3D fields with various interpolation
    methods and coordinate systems.

    Parameters
    ----------
    label : str
        Descriptive label for the field
    dim : int
        Spatial dimensions (0, 1, 2, or 3)
    field : dict, optional
        For 0D fields: {'x': float, 'y': float, 'z': float}
        For ND fields: {'x': interpolator, 'y': interpolator, 'z': interpolator}
    scaling : float
        Global scaling factor applied to field values
    units : str
        Spatial units ('m', 'cm', 'mm')
    debug : bool
        Enable debug output

    Examples
    --------
    # Constant field
    > B = Field(dim=0, field={'x': 0, 'y': 0, 'z': 1.0})
    > B([0, 0, 0])
    (0.0, 0.0, 1.0)

    # Load from file
    > B = Field.from_file('magnetic_field.table')
    > Bx, By, Bz = B(np.array([[0.1, 0.2, 0.3]]))
    """
    def __init__(self,
                 label: str = "Field",
                 dim: int = 0,
                 field: Optional[Dict] = None,
                 scaling: float = 1.0,
                 units: str = "m",
                 debug: bool = False,
                 method: str = "linear",
                 interpolator_backend: str = 'auto'):

        self._label = label
        self._dim = dim
        self._scaling = scaling
        self._debug = debug
        self._filename = None
        self._metadata = {}
        self._interpolator_backend = interpolator_backend
        self._method = method

        # Unit conversion.
        #
        # NOTE: `units` has never actually rescaled anything. `_unit_scale` is
        # stored here and carried through the pickle round-trip, but it is
        # never applied to grid coordinates or to field values. Quietly
        # accepting a unit that implies a conversion therefore lies to the
        # caller -- the field comes back in whatever units the arrays were
        # already in. Refuse those instead of converting, because converting
        # now would silently change the meaning of every existing call site.
        # Units that are already SI (scale 1.0) are no-ops and stay accepted.
        if units not in UNIT_SCALES:
            raise ValueError(f"Unknown unit '{units}'. Must be one of {list(UNIT_SCALES.keys())}")
        self._unit_scale = UNIT_SCALES[units]
        if self._unit_scale != 1.0:
            raise NotImplementedError(
                f"Field(units={units!r}) implies a factor of {self._unit_scale} to reach "
                f"SI, but `units` is not applied to grid coordinates or field values -- "
                f"it is stored and never used, so the field would silently stay in the "
                f"units the arrays were already in. Convert to SI (meters, Tesla, V/m) "
                f"before constructing the Field. For a field-value factor use "
                f"`scaling=`, which IS applied (by __call__ and by save_to_h5part). "
                f"No-op units that remain accepted: "
                f"{sorted(k for k, v in UNIT_SCALES.items() if v == 1.0)}."
            )

        # Initialize field storage
        self._field = {"x": None, "y": None, "z": None}
        if field is not None:
            self._field = field

        # Raw grid axes / nodal values (populated by from_arrays / from_file).
        # Kept alongside the interpolators so saving is a direct array dump
        # instead of an interpolator round-trip.
        self._grid = None
        self._values = None

        # Optional nodal scalar potential on the same grid (2026-10-15; from_arrays(potential=...), e.g. a sampled
        # analytic electrostatic field): V for an E field, field = -grad(potential). Its interpolator is built on
        # first use. Saved by save_pickle only.
        self._potential = None
        self._potential_interp = None

        # Dispatch table for different dimensions
        self._call_dispatch = {
            0: self._get_field_0d,
            1: self._get_field_1d,
            2: self._get_field_2d,
            3: self._get_field_3d
        }

    def plot(self,
             axis: str = 'z',
             intersect: float = 0.0,
             limits: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
             **kwargs):
        """
        Quick plot of field on a plane (convenience method).

        Parameters
        ----------
        axis : str
            Axis perpendicular to plot plane ('x', 'y', or 'z')
        intersect : float
            Position along perpendicular axis [m]
        limits : tuple of tuples, optional
            Plot limits ((min1, max1), (min2, max2))
        **kwargs
            Additional arguments passed to plot_field_slice()

        Returns
        -------
        fig, axes : matplotlib Figure and Axes

        Examples
        --------
        > field = Field.from_file('magnetic.table')
        > field.plot(axis='z', intersect=0.0)

        > # Custom limits
        > field.plot(axis='x', intersect=0.01,
        ...            limits=((-0.05, 0.05), (-0.05, 0.05)))
        """
        from .field_src.field_visualization import plot_field_slice

        return plot_field_slice(self, axis=axis, intersect=intersect,
                                limits=limits, **kwargs)

    # ========================================================================
    # Core API
    # ========================================================================

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        """
        Evaluate field at points.

        Parameters
        ----------
        pts : array_like
            Points to evaluate. Shape must be (M, 3) where M is number of points.
            Single points should be passed as [[x, y, z]] (shape (1, 3)).

        Returns
        -------
        field_values : np.ndarray(M, 3)
            Field components [Fx, Fy, Fz] at each point.
            Always returns 2D array, even for single point.

        Examples
        --------
        > field = Field(dim=0, field={'x': 1.0, 'y': 0.0, 'z': 0.0})
        > field([[0, 0, 0]])  # Single point
        array([[1., 0., 0.]])

        > field([[0, 0, 0], [1, 1, 1]])  # Multiple points
        array([[1., 0., 0.],
               [1., 0., 0.]])
        """
        pts = np.atleast_2d(pts)

        if pts.shape[1] != 3:
            raise ValueError(f"Points must have shape (M, 3), got {pts.shape}")

        return self._call_dispatch[self._dim](pts)

    def __str__(self) -> str:
        if self._dim == 0:
            vals = [self._field[k] for k in ['x', 'y', 'z']]
            return f"Field '{self._label}' (0D constant): {vals}"
        else:
            return f"Field '{self._label}' ({self._dim}D interpolated)"

    def __repr__(self) -> str:
        return f"Field(label='{self._label}', dim={self._dim}, scaling={self._scaling})"

    # Field algebra (+, -, *, sum) is inherited from FieldBase.

    # ========================================================================
    # Class Methods (Loaders)
    # ========================================================================

    @classmethod
    def from_file(cls, filename: str, **kwargs) -> 'Field':
        """
        Load field from file, auto-detecting format from extension.

        Parameters
        ----------
        filename : str
            Path to field file
        **kwargs
            Additional arguments passed to specific loader

        Returns
        -------
        Field
            Loaded field object
        """
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Field file not found: {filename}")

        _, ext = os.path.splitext(filename)

        field = cls(**kwargs)
        field._filename = filename

        if ext == ".pickle":
            field._load_pickle(filename)
            _data = None
        elif ext == ".h5" or ext == ".h5part":
            _data = field._load_h5part(filename, **kwargs)
        elif ext == ".table":
            _data = field._load_opera_table(filename, **kwargs)
        elif ext == ".comsol":
            _data = field._load_comsol(filename, **kwargs)
        elif ext == ".txt":
            # COMSOL's DEFAULT export extension is .txt: sniff the header.
            with open(filename, 'r') as f:
                first = f.readline()
            if first.lstrip().startswith("% Model"):
                _data = field._load_comsol(filename, **kwargs)
            else:
                raise ValueError(
                    f".txt file is not a recognized COMSOL export "
                    f"(expected a '% Model:' header): {filename}")
        elif ext == ".dat":
            _data = field._load_opal_midplane(filename, **kwargs)
        elif ext == ".map":
            _data = field._load_aima_agora(filename, **kwargs)
        elif ext == ".vtu":
            # COMSOL VTK unstructured export of a regular-grid map (2026-09-15); loader kwargs:
            # array=<name>, negate=True (pre-BCS coil direction -> BCS convention), res=<m> for a volume mesh
            _data = load_vtu(filename, **{k: v for k, v in kwargs.items() if k in ("array", "negate", "res")})
        else:
            raise ValueError(f"Unknown file extension: {ext}")

        if _data is not None:
            # Determine dimensionality
            grid_points = [_data['grid'][k] for k in ['x', 'y', 'z']
                           if k in _data['grid'] and len(_data['grid'][k]) > 1]
            field._dim = _data['dim']
            field._metadata = _data['metadata']
            # 2026-10-15: keep the loader's field type ('magnetic' / 'electric'), which used to be dropped here;
            # Field.field_type reports it and save('.comsol') labels the columns with it
            if _data.get('field_type') and isinstance(field._metadata, dict):
                field._metadata.setdefault('field_type', _data['field_type'])

            # Keep the raw arrays (direct saving, no interpolator round-trip)
            field._grid = {k: np.asarray(v) for k, v in _data['grid'].items()}
            field._values = {k: np.asarray(v) for k, v in _data['values'].items()}

            # Create interpolators
            for component in ['x', 'y', 'z']:
                if component in _data['values']:
                    field._field[component] = get_interpolator(
                        points=tuple(grid_points),
                        values=_data['values'][component],
                        bounds_error=False,
                        fill_value=0.0,
                        method=field._method,
                        backend=field._interpolator_backend  # Use selected backend
                    )

        return field

    @classmethod
    def from_arrays(cls,
                    grid: Dict[str, np.ndarray],
                    values: Dict[str, np.ndarray],
                    potential: Optional[np.ndarray] = None,
                    **kwargs) -> 'Field':
        """
        Create field from numpy arrays.

        Parameters
        ----------
        grid : dict
            Grid definition: {'x': x_array, 'y': y_array, 'z': z_array}
            1D arrays defining grid points in each dimension
        values : dict
            Field values: {'x': fx_array, 'y': fy_array, 'z': fz_array}
            ND arrays with field components
        potential : np.ndarray, optional
            Scalar potential on the same nodes, shaped like the value arrays (field = -grad(potential); V for an
            electric field). Evaluated by ``Field.potential``; saved by ``save_pickle`` only.
        **kwargs
            Additional Field constructor arguments

        Returns
        -------
        Field
            Field object with interpolators
        """
        field = cls(**kwargs)

        # Determine dimensionality
        grid_points = [grid[k] for k in ['x', 'y', 'z'] if k in grid and len(grid[k]) > 1]
        field._dim = len(grid_points)

        # Keep the raw arrays (direct saving, no interpolator round-trip)
        field._grid = {k: np.asarray(v) for k, v in grid.items()}
        field._values = {k: np.asarray(v) for k, v in values.items()}
        if potential is not None:
            potential = np.asarray(potential, dtype=np.float64)
            ref = next(iter(field._values.values()))
            if potential.shape != ref.shape:
                raise ValueError(f"potential shape {potential.shape} does not match the value arrays {ref.shape}")
            field._potential = potential

        # Create interpolators
        for component in ['x', 'y', 'z']:
            if component in values:
                field._field[component] = get_interpolator(
                    points=tuple(grid_points),
                    values=values[component],
                    bounds_error=False,
                    fill_value=0.0,
                    method=field._method,
                    backend=field._interpolator_backend  # Use selected backend
                )

        return field

    @classmethod
    def zero(cls, dim: int = 3) -> 'Field':
        """Create a zero field (for omitting E or B)"""
        if dim == 0:
            return cls(label="Zero Field", dim=0, field={'x': 0.0, 'y': 0.0, 'z': 0.0})
        else:
            # Create minimal interpolator
            grid = [np.array([-1e20, 1e20]) for _ in range(dim)]
            vals = np.zeros([2] * dim)
            field = cls(label="Zero Field", dim=dim)
            for component in ['x', 'y', 'z']:
                field._field[component] = get_interpolator(
                    points=tuple(grid),
                    values=vals,
                    bounds_error=False,
                    fill_value=0.0,
                    backend='scipy'  # Zero field is trivial, use scipy
                )
            return field

    # ========================================================================
    # Properties
    # ========================================================================

    @property
    def label(self) -> str:
        return self._label

    @label.setter
    def label(self, value: str):
        self._label = value

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def scaling(self) -> float:
        return self._scaling

    @scaling.setter
    def scaling(self, value: float):
        self._scaling = value

    @property
    def metadata(self) -> dict:
        return self._metadata

    @property
    def grid(self) -> Optional[Dict[str, np.ndarray]]:
        """Raw grid axes {'x','y','z'} (1D, meters), or None if not grid-based."""
        return self._grid

    @property
    def grid_values(self) -> Optional[Dict[str, np.ndarray]]:
        """Raw UNSCALED nodal field values on the grid, or None if not grid-based.

        Note: ``scaling`` is applied on evaluation (``__call__``) and on save,
        not to these stored arrays.
        """
        return self._values

    @property
    def grid_potential(self) -> Optional[np.ndarray]:
        """Raw UNSCALED nodal scalar potential on the grid (shaped like the value arrays), or None."""
        return getattr(self, "_potential", None)

    @property
    def field_type(self) -> Optional[str]:
        """'magnetic' or 'electric' when known (recorded by the loaders and by FieldBase.to_field), else None."""
        md = self._metadata if isinstance(self._metadata, dict) else {}
        ftype = md.get('field_type')
        return ftype if ftype in ('magnetic', 'electric') else None

    def potential(self, pts: np.ndarray) -> np.ndarray:
        """
        Interpolated scalar potential at points (M, 3) -> (M,), with ``scaling`` applied like the field.

        Available when the Field was built with a nodal potential (``from_arrays(potential=...)``, e.g. a sampled
        analytic electrostatic field); otherwise raises NotImplementedError like FieldBase.potential.
        """
        if getattr(self, "_potential", None) is None:  # getattr: Field objects pickled whole by older versions
            raise NotImplementedError(f"Field '{self._label}' carries no scalar potential")
        if getattr(self, "_potential_interp", None) is None:
            axes = tuple(np.asarray(self._grid[k]) for k in ('x', 'y', 'z')
                         if k in self._grid and len(self._grid[k]) > 1)
            self._potential_interp = get_interpolator(points=axes, values=self._potential, bounds_error=False,
                                                      fill_value=0.0, method=self._method,
                                                      backend=self._interpolator_backend)
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        if pts.shape[1] != 3:
            raise ValueError(f"Points must have shape (M, 3), got {pts.shape}")
        q = {3: pts, 2: pts[:, :2], 1: pts[:, 2:3]}[self._dim]
        return self._scaling * np.asarray(self._potential_interp(q), dtype=np.float64).reshape(len(pts))

    def _grid_and_values(self) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Return (grid, scaled values), reconstructing from the interpolators
        if the raw arrays are unavailable (e.g. fields from old pickles)."""
        if self._grid is not None and self._values is not None:
            values = {k: self._scaling * np.asarray(v) for k, v in self._values.items()}
            return self._grid, values

        # Fallback: reconstruct from an interpolator's grid and evaluate on it.
        interp = self._field.get("x") or self._field.get("y") or self._field.get("z")
        if interp is None or not hasattr(interp, "grid") or interp.grid is None:
            raise ValueError(
                "Field has no raw grid arrays and its interpolators do not expose "
                "a grid; cannot save this field to a grid-based format."
            )
        axes = [np.asarray(g) for g in interp.grid]
        spatial = ['x', 'y', 'z'][:len(axes)]
        grid = {k: a for k, a in zip(spatial, axes)}
        mesh = np.meshgrid(*axes, indexing='ij')
        pts_nd = np.column_stack([m.ravel() for m in mesh])
        # Pad to (M, 3) for __call__ (missing coordinates evaluate at 0).
        pts = np.zeros((pts_nd.shape[0], 3))
        pts[:, :pts_nd.shape[1]] = pts_nd
        b = self(pts)  # (M, 3), scaling applied by __call__
        shape = tuple(len(a) for a in axes)
        values = {c: b[:, i].reshape(shape) for i, c in enumerate(('x', 'y', 'z'))}
        return grid, values

    def save(self, filename: str, **kwargs) -> int:
        """
        Save the field to file, dispatching on the extension (mirror of from_file).

        Supported: '.comsol' (text table via write_comsol), '.h5'/'.h5part'
        (save_to_h5part), '.pickle' (save_pickle). Extra kwargs are passed to
        the format writer (e.g. components='z' for a midplane Bz-only .comsol).
        """
        _, ext = os.path.splitext(filename)
        ext = ext.lower()

        if ext == ".pickle":
            self.save_pickle(filename)
            return 0
        if ext in (".h5", ".h5part"):
            return self.save_to_h5part(filename, **kwargs)
        if ext == ".comsol":
            grid, values = self._grid_and_values()
            # column labels / unit string follow the field type when it is known (write_comsol's default otherwise)
            if self.field_type is not None:
                kwargs.setdefault("field_type", self.field_type)
            return write_comsol(filename, grid, values, **kwargs)

        raise ValueError(
            f"Unknown output extension '{ext}'. Supported: .comsol, .h5, .h5part, .pickle"
        )

    # ========================================================================
    # Internal Evaluation Methods
    # ========================================================================

    def _get_field_0d(self, pts: np.ndarray) -> np.ndarray:
        """
        Constant field (same everywhere).

        Returns
        -------
        field_values : np.ndarray(M, 3)
            Field components [Fx, Fy, Fz] for M points
        """
        M = len(pts)
        fx = self._scaling * self._field["x"] * np.ones(M)
        fy = self._scaling * self._field["y"] * np.ones(M)
        fz = self._scaling * self._field["z"] * np.ones(M)

        return np.column_stack([fx, fy, fz])

    def _get_field_1d(self, pts: np.ndarray) -> np.ndarray:
        """
        1D field (varies with z only).

        Returns
        -------
        field_values : np.ndarray(M, 3)
            Field components [Fx, Fy, Fz] for M points
        """
        z = pts[:, 2]

        fx = self._scaling * self._field["x"](z)
        fy = self._scaling * self._field["y"](z)
        fz = self._scaling * self._field["z"](z)

        return np.column_stack([fx, fy, fz])

    def _get_field_2d(self, pts: np.ndarray) -> np.ndarray:
        """
        2D field (varies with x, y).

        Returns
        -------
        field_values : np.ndarray(M, 3)
            Field components [Fx, Fy, Fz] for M points
        """
        xy = pts[:, :2]

        fx = self._scaling * self._field["x"](xy)
        fy = self._scaling * self._field["y"](xy)
        fz = self._scaling * self._field["z"](xy)

        return np.column_stack([fx, fy, fz])

    def _get_field_3d(self, pts: np.ndarray) -> np.ndarray:
        """
        3D field (varies with x, y, z).

        Returns
        -------
        field_values : np.ndarray(M, 3)
            Field components [Fx, Fy, Fz] for M points
        """
        # 2026-09-15: three numba components on one grid are evaluated in a single pass (one cell search per
        # point instead of three); anything else takes the per-component path below
        fused = interp3d_components(self._field["x"], self._field["y"], self._field["z"], pts)
        if fused is not None:
            return self._scaling * fused
        fx = self._scaling * self._field["x"](pts)
        fy = self._scaling * self._field["y"](pts)
        fz = self._scaling * self._field["z"](pts)

        return np.column_stack([fx, fy, fz])

    # ========================================================================
    # File I/O (Stubs - will be populated by field_loaders.py)
    # ========================================================================

    def _load_pickle(self, filename: str):
        """Load field from pickle file"""
        with open(filename, "rb") as f:
            data = InterpolatorUnpickler(f).load()

        # Restore attributes ('_potential' only in pickles written since 2026-10-15)
        for key in ['_label', '_dim', '_scaling', '_field', '_unit_scale', '_metadata',
                    '_grid', '_values', '_potential']:
            if key in data:
                setattr(self, key, data[key])
        self._potential_interp = None

    def save_pickle(self, filename: str):
        """Save field to pickle file"""
        data = {
            '_label': self._label,
            '_dim': self._dim,
            '_scaling': self._scaling,
            '_field': self._field,
            '_unit_scale': self._unit_scale,
            '_metadata': self._metadata,
            '_grid': self._grid,
            '_values': self._values,
            '_potential': getattr(self, '_potential', None)
        }

        with open(filename, "wb") as f:
            pickle.dump(data, f)

        print(f"Saved field to {filename}")

    def save_to_h5part(self,
                       filename: str,
                       spacing: Optional[Union[List[float], np.ndarray]] = None,
                       r_min: Optional[Union[List[float], np.ndarray]] = None,
                       r_max: Optional[Union[List[float], np.ndarray]] = None,
                       efield: Optional[Dict[str, np.ndarray]] = None,
                       resonance_frequency_hz: float = 32800000.0) -> int:
        """
        Save field to H5Part format.

        Parameters
        ----------
        filename : str
            Output filename (should end with .h5 or .h5part)
        spacing : array_like, optional
            Grid spacing [dx, dy, dz] in meters. If not provided, will be
            auto-detected from the interpolator grid.
        r_min : array_like, optional
            Minimum grid extent [xmin, ymin, zmin] in meters. If not provided,
            will be auto-detected from the interpolator grid.
        r_max : array_like, optional
            Maximum grid extent [xmax, ymax, zmax] in meters. If not provided,
            will be auto-detected from the interpolator grid.
        efield : dict, optional
            Electric field components {'x': Ex, 'y': Ey, 'z': Ez} as 3D arrays.
            If not provided, E-field will be written as zeros.
        resonance_frequency_hz : float, optional
            Value written to the file-level "Resonance Frequency(Hz)" attribute.

        Returns
        -------
        int
            0 on success

        Notes
        -----
        - Only 3D fields are supported for H5Part output
        - The file format follows the H5Part specification with Efield and Hfield groups
        - Data is stored with shape (nz, ny, nx) in the file
        """
        assert self._dim == 3, "Saving to h5part only implemented for 3D fields at the moment!"

        # Auto-detect grid parameters from interpolator if not provided
        if spacing is None or r_min is None or r_max is None:
            # Get grid from the first available interpolator
            interp = self._field["x"]
            if hasattr(interp, 'grid') and interp.grid is not None:
                grid = interp.grid
                if spacing is None:
                    spacing = [grid[0][1] - grid[0][0],
                               grid[1][1] - grid[1][0],
                               grid[2][1] - grid[2][0]]
                if r_min is None:
                    r_min = [grid[0][0], grid[1][0], grid[2][0]]
                if r_max is None:
                    r_max = [grid[0][-1], grid[1][-1], grid[2][-1]]
            else:
                raise ValueError(
                    "Grid parameters (spacing, r_min, r_max) must be provided "
                    "for fields without accessible grid information"
                )

        spacing = np.asarray(spacing, dtype=np.float64)
        r_min = np.asarray(r_min, dtype=np.float64)
        r_max = np.asarray(r_max, dtype=np.float64)

        # Calculate number of points in each dimension (rint: guard against
        # floating-point truncation silently dropping a grid plane)
        nr = np.rint((r_max - r_min) / spacing + 1).astype(int)

        if self._debug:
            print(f"Saving field to '{os.path.split(filename)[1]}'")
            print(f"r_min = {r_min}, r_max = {r_max}")
            print(f"spacing = {spacing}")
            print(f"grid size = {nr}")

        # Use the stored nodal arrays directly when they match the requested grid
        # (no interpolator round-trip); otherwise evaluate the interpolators.
        use_raw = (
            self._grid is not None and self._values is not None
            and all(k in self._grid for k in ('x', 'y', 'z'))
            and tuple(len(self._grid[k]) for k in ('x', 'y', 'z')) == tuple(nr)
            and all(np.allclose([self._grid[k][0], self._grid[k][-1]],
                                [r_min[i], r_max[i]])
                    for i, k in enumerate(('x', 'y', 'z')))
        )

        if use_raw:
            shape = tuple(nr)
            _bx = self._scaling * np.asarray(self._values['x']).reshape(shape)
            _by = self._scaling * np.asarray(self._values['y']).reshape(shape)
            _bz = self._scaling * np.asarray(self._values['z']).reshape(shape)
        else:
            # Generate meshgrid for field evaluation
            x_mesh, y_mesh, z_mesh = np.meshgrid(
                np.linspace(r_min[0], r_max[0], nr[0]),
                np.linspace(r_min[1], r_max[1], nr[1]),
                np.linspace(r_min[2], r_max[2], nr[2]),
                indexing='ij', sparse=False
            )

            # Evaluate field at all grid points
            # The interpolator expects (M, 3) array, so we need to flatten and stack
            pts = np.column_stack([x_mesh.ravel(), y_mesh.ravel(), z_mesh.ravel()])

            # Get field values (scaled)
            field_values = self(pts)  # Returns (M, 3) array
            _bx = field_values[:, 0].reshape(nr[0], nr[1], nr[2])
            _by = field_values[:, 1].reshape(nr[0], nr[1], nr[2])
            _bz = field_values[:, 2].reshape(nr[0], nr[1], nr[2])

        # Transpose data from (nx, ny, nz) to the file's (nz, ny, nx) layout
        _data = {
            "null": np.zeros([nr[2], nr[1], nr[0]]),
            "hx": np.ascontiguousarray(np.transpose(_bx, (2, 1, 0))),
            "hy": np.ascontiguousarray(np.transpose(_by, (2, 1, 0))),
            "hz": np.ascontiguousarray(np.transpose(_bz, (2, 1, 0))),
        }

        # Add E-field if provided
        if efield is not None:
            _data["ex"] = np.ascontiguousarray(np.transpose(np.asarray(efield['x']), (2, 1, 0)))
            _data["ey"] = np.ascontiguousarray(np.transpose(np.asarray(efield['y']), (2, 1, 0)))
            _data["ez"] = np.ascontiguousarray(np.transpose(np.asarray(efield['z']), (2, 1, 0)))

        # Create new h5 file
        try:
            os.remove(filename)
        except Exception:
            pass

        h5_file = h5py.File(filename, "w")

        # Create the zeroth step and the Block inside of it
        h5_file.attrs.__setitem__("Resonance Frequency(Hz)",
                                  np.array([float(resonance_frequency_hz)]))
        step0 = h5_file.create_group("Step#0")
        block = step0.create_group("Block")

        # Create the E Field group
        e_field = block.create_group("Efield")

        # Store the x, y, and z data for the E Field
        e_field.create_dataset("0", data=_data["null"] if efield is None else _data["ex"])
        e_field.create_dataset("1", data=_data["null"] if efield is None else _data["ey"])
        e_field.create_dataset("2", data=_data["null"] if efield is None else _data["ez"])

        # Set the spacing and origin attributes for the E Field group
        e_field.attrs.__setitem__("__Spacing__", spacing)
        e_field.attrs.__setitem__("__Origin__", r_min)

        # Create the H Field group
        h_field = block.create_group("Hfield")

        # Store the x, y, and z data points for the H Field
        h_field.create_dataset("0", data=_data["hx"])
        h_field.create_dataset("1", data=_data["hy"])
        h_field.create_dataset("2", data=_data["hz"])

        # Set the spacing and origin attributes for the H Field group
        h_field.attrs.__setitem__("__Spacing__", spacing)
        h_field.attrs.__setitem__("__Origin__", r_min)

        if self._debug:
            print("\nBfield Shape:")
            print(_data["hx"].shape)

        # Close the file
        h5_file.close()

        return 0

    @staticmethod
    def _load_h5part(filename: str, **kwargs):
        """Load from H5Part format"""
        return load_h5part(filename)

    @staticmethod
    def _load_opera_table(filename: str, **kwargs):
        """Load from OPERA table format"""
        return load_opera_table(filename)

    @staticmethod
    def _load_comsol(filename: str, **kwargs):
        """Load from COMSOL export format"""
        return load_comsol(filename)

    @staticmethod
    def _load_opal_midplane(filename: str, **kwargs):
        """Load from OPAL midplane format"""
        return load_opal_midplane(filename)

    @staticmethod
    def _load_aima_agora(filename: str, **kwargs):
        """Load from AIMA Agora format"""
        return load_aima_agora(filename)


# ============================================================================
# Numba Kernel for Composite Fields
# ============================================================================

@njit(parallel=True, fastmath=True, nogil=True, cache=True)
def _composite_field_add_kernel(field_out, field_in, weight):
    """
    Numba kernel for weighted field addition (parallelized across points).

    Accumulates weighted field contributions: field_out += weight * field_in

    Parameters
    ----------
    field_out : np.ndarray(M, 3)
        Output array (modified in-place)
    field_in : np.ndarray(M, 3)
        Input field values
    weight : float
        Weight factor
    """
    M = field_out.shape[0]

    for i in prange(M):
        # Unrolled loop for 3 components (faster than inner loop)
        field_out[i, 0] += weight * field_in[i, 0]
        field_out[i, 1] += weight * field_in[i, 1]
        field_out[i, 2] += weight * field_in[i, 2]


# ============================================================================
# Composite Fields
# ============================================================================

class CompositeField(FieldBase):
    """
    Linear combination of multiple fields.

    Allows field algebra: F_total = a*F1 + b*F2 + c*F3

    Uses Numba JIT parallelization for efficient batch queries when M > 100.

    Parameters
    ----------
    fields : list of Field
        Component fields
    weights : list of float
        Weights for each field

    Examples
    --------
    > B_main = Field.from_file('main_magnet.table')
    > B_corr = Field.from_file('correction_coils.table')
    > B_total = CompositeField([B_main, B_corr], [1.0, 0.8])
    > B_values = B_total([[0, 0, 0]])  # Returns (1, 3) array
    """

    def __init__(self, fields: List[FieldBase], weights: List[float]):
        if len(fields) != len(weights):
            raise ValueError("Number of fields must match number of weights")

        self.fields = fields
        self.weights = np.array(weights, dtype=np.float64)
        self.n_fields = len(fields)

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        """
        Evaluate composite field at points.

        Uses Numba parallelization for large queries (M > 100).

        Returns
        -------
        field_values : np.ndarray(M, 3)
            Sum of weighted field components
        """
        pts = np.atleast_2d(pts)
        M = len(pts)

        # Initialize output array
        field_total = np.zeros((M, 3), dtype=np.float64)

        # Choose algorithm based on query size
        if HAS_NUMBA and M > 100:
            # Use parallel Numba kernel for large queries
            for field, weight in zip(self.fields, self.weights):
                field_values = field(pts)  # Returns (M, 3)
                _composite_field_add_kernel(field_total, field_values, weight)
        else:
            # Use simple NumPy for small queries (less overhead)
            for field, weight in zip(self.fields, self.weights):
                field_values = field(pts)  # Returns (M, 3)
                field_total += weight * field_values

        return field_total

    def potential(self, pts: np.ndarray) -> np.ndarray:
        """Weighted sum of the member potentials (every member must have one)."""
        pts = np.atleast_2d(pts)
        total = np.zeros(len(pts), dtype=np.float64)
        for field, weight in zip(self.fields, self.weights):
            if not isinstance(field, FieldBase):
                raise NotImplementedError(f"member {field!r} of the CompositeField has no potential")
            total += weight * np.asarray(field.potential(pts), dtype=np.float64).reshape(len(pts))
        return total

    @property
    def field_type(self) -> Optional[str]:
        """The members' common field type ('magnetic' / 'electric'), None when unknown or mixed."""
        types = {getattr(f, "field_type", None) for f in self.fields}
        return types.pop() if len(types) == 1 else None

    # Flat sums: (a + b) + c is one CompositeField of three members, not a nest of two-member ones.
    def __add__(self, other):
        if isinstance(other, numbers.Real):
            return super().__add__(other)
        return CompositeField(list(self.fields) + [other], list(self.weights) + [1.0])

    def __sub__(self, other):
        if isinstance(other, numbers.Real):
            return super().__sub__(other)
        return CompositeField(list(self.fields) + [other], list(self.weights) + [-1.0])

    def __mul__(self, scalar: float):
        return CompositeField(list(self.fields), [scalar * w for w in self.weights])

    def __str__(self):
        return f"CompositeField with {len(self.fields)} components"


class ScaledField(FieldBase):
    """
    Field with scaling and offset: F_new = scale * F_old + offset

    Parameters
    ----------
    field : FieldBase
        Base field
    scale : float
        Multiplicative factor
    offset : float
        Additive offset (applied to all components)
    """

    def __init__(self, field: FieldBase, scale: float = 1.0, offset: float = 0.0):
        self.field = field
        self.scale = scale
        self.offset = offset

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        """
        Evaluate scaled field at points.

        Returns
        -------
        field_values : np.ndarray(M, 3)
            Scaled and offset field values
        """
        field_values = self.field(pts)  # always returns (M, 3)
        return self.scale * field_values + self.offset

    def potential(self, pts: np.ndarray) -> np.ndarray:
        """scale * potential of the wrapped field (a constant component offset has no potential)."""
        if self.offset != 0.0 or not isinstance(self.field, FieldBase):
            raise NotImplementedError("ScaledField with an offset, or wrapping a plain callable, has no potential")
        return self.scale * self.field.potential(pts)

    @property
    def field_type(self) -> Optional[str]:
        return getattr(self.field, "field_type", None)


class TimedField(FieldBase):
    """
    Harmonically modulated field: F(pts, t) = static(pts) * cos(omega * t + phase).

    Time is FROZEN between ``set_time()`` calls: ``__call__`` always uses the
    last time set, so a multi-stage integrator (e.g. RK4) evaluates a
    consistent snapshot within one step. ``PyPATools.trackers.Tracker``
    duck-types ``set_time`` and advances it to the step midpoint before each
    push (second-order accurate phase freezing); any other driver must call
    ``set_time`` itself.

    Parameters
    ----------
    static_field : FieldBase or callable
        Spatial pattern, evaluated as ``static_field(pts) -> (M, 3)``.
    omega : float
        Angular frequency [rad/s].
    phase : float
        Phase offset [rad].
    t : float
        Initial frozen time [s].
    """

    def __init__(self, static_field, omega: float, phase: float = 0.0, t: float = 0.0):
        self.static = static_field
        self.omega = float(omega)
        self.phase = float(phase)
        self.t = float(t)

    def set_time(self, t: float):
        """Freeze the modulation time [s] used by subsequent evaluations."""
        self.t = float(t)

    def amplitude(self) -> float:
        """Current modulation factor cos(omega * t + phase)."""
        return float(np.cos(self.omega * self.t + self.phase))

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        return self.static(pts) * np.cos(self.omega * self.t + self.phase)

    def potential(self, pts: np.ndarray) -> np.ndarray:
        if not isinstance(self.static, FieldBase):
            raise NotImplementedError("TimedField wrapping a plain callable has no potential")
        return self.static.potential(pts) * np.cos(self.omega * self.t + self.phase)

    def __str__(self):
        return (f"TimedField(omega={self.omega:.6e} rad/s, phase={self.phase:.4f} rad, "
                f"t={self.t:.6e} s) wrapping {self.static}")


# ============================================================================
# Field Map Container
# ============================================================================

class FieldMap:
    """
    Container for electric and magnetic fields.

    Used when both E and B fields are defined in the same simulation region.
    Commonly loaded from single HDF5 file containing both fields.

    Parameters
    ----------
    efield : FieldBase, optional
        Electric field
    bfield : FieldBase, optional
        Magnetic field
    metadata : dict, optional
        Additional information (frequency, geometry, etc.)

    Examples
    --------
    # Load from H5Part file with both E and B
    > fieldmap = FieldMap.from_h5part('rf_cavity.h5')
    > Ex, Ey, Ez = fieldmap.efield([0, 0, 0])
    > Bx, By, Bz = fieldmap.bfield([0, 0, 0])
    """

    def __init__(self,
                 efield: Optional[FieldBase] = None,
                 bfield: Optional[FieldBase] = None,
                 metadata: Optional[dict] = None):
        self.efield = efield if efield is not None else Field.zero()
        self.bfield = bfield if bfield is not None else Field.zero()
        self.metadata = metadata if metadata is not None else {}

    @classmethod
    def from_h5part(cls, filename: str, iteration: int = 0) -> 'FieldMap':
        """
        Load E and B fields from H5Part file.

        Parameters
        ----------
        filename : str
            Path to H5Part file
        iteration : int
            Time step to load (default: 0)

        Returns
        -------
        FieldMap
            Container with both fields
        """
        # Stub - will be implemented with openpmd_io.py
        raise NotImplementedError("H5Part FieldMap loader will be implemented by agent")

    @classmethod
    def from_fields(cls, efield: FieldBase, bfield: FieldBase, **metadata) -> 'FieldMap':
        """Create FieldMap from existing Field objects"""
        return cls(efield=efield, bfield=bfield, metadata=metadata)

    def __str__(self):
        return f"FieldMap(E: {self.efield}, B: {self.bfield})"


# ============================================================================
# Utility Functions
# ============================================================================

def _sampling_axes(like=None, x=None, y=None, z=None, bounds=None, spacing=None) -> List[np.ndarray]:
    """The three 1D axes [m] of a sampling grid for FieldBase.to_field (see there for the precedence)."""
    if x is not None or y is not None or z is not None:
        if x is None or y is None or z is None:
            raise ValueError("explicit axes need all three of x, y and z")
        axes = [np.atleast_1d(np.asarray(a, dtype=np.float64)) for a in (x, y, z)]
    elif like is not None:
        grid = getattr(like, "grid", None)
        if grid is None and isinstance(like, dict):
            grid = like
        if grid is None or not all(k in grid for k in ("x", "y", "z")):
            raise ValueError("like= needs a gridded Field (or a grid dict) with 'x', 'y' and 'z' axes")
        axes = [np.atleast_1d(np.asarray(grid[k], dtype=np.float64)) for k in ("x", "y", "z")]
        if bounds is not None:
            cut = []
            for a, (lo, hi) in zip(axes, bounds):
                tol = 1e-9 * max(1.0, float(np.max(np.abs(a))))
                cut.append(a[(a >= lo - tol) & (a <= hi + tol)])
            axes = cut
    elif bounds is not None and spacing is not None:
        steps = np.broadcast_to(np.asarray(spacing, dtype=np.float64), (3,))
        axes = []
        for (lo, hi), d in zip(bounds, steps):
            n = int(np.rint((hi - lo) / d)) + 1 if hi > lo else 1
            axes.append(np.linspace(lo, hi, max(n, 1)))
    else:
        raise ValueError("give the sampling grid as like=<Field>, as x=, y=, z= axes, or as bounds= and spacing=")
    for a in axes:
        if a.ndim != 1 or len(a) == 0 or (len(a) > 1 and np.any(np.diff(a) <= 0.0)):
            raise ValueError("sampling axes must be non-empty, 1D and strictly increasing")
    return axes


def cartesian_to_cylindrical(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert Cartesian to cylindrical coordinates.

    Parameters
    ----------
    x, y, z : np.ndarray
        Cartesian coordinates

    Returns
    -------
    r, theta, z : np.ndarray
        Cylindrical coordinates (theta in radians)
    """
    r = np.sqrt(x ** 2 + y ** 2)
    theta = np.arctan2(y, x)
    return r, theta, z


def cylindrical_to_cartesian(r: np.ndarray, theta: np.ndarray,
                             z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert cylindrical to Cartesian coordinates.

    Parameters
    ----------
    r, theta, z : np.ndarray
        Cylindrical coordinates (theta in radians)

    Returns
    -------
    x, y, z : np.ndarray
        Cartesian coordinates
    """
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return x, y, z


def transform_cylindrical_field_to_cartesian(r: np.ndarray, theta: np.ndarray, z: np.ndarray,
                                             fr: np.ndarray, ftheta: np.ndarray, fz: np.ndarray) -> Tuple:
    """
    Transform field components from cylindrical to Cartesian.

    Parameters
    ----------
    r, theta, z : np.ndarray
        Position in cylindrical coords (theta in radians)
    fr, ftheta, fz : np.ndarray
        Field components in cylindrical basis

    Returns
    -------
    x, y, z, fx, fy, fz : np.ndarray
        Position and field in Cartesian coords
    """
    x = r * np.cos(theta)
    y = r * np.sin(theta)

    fx = fr * np.cos(theta) - ftheta * np.sin(theta)
    fy = fr * np.sin(theta) + ftheta * np.cos(theta)

    return x, y, z, fx, fy, fz


# ============================================================================
# Analytic fields (re-exported)
# ============================================================================
# The analytic quadrupoles live in field_src/analytic_quadrupole.py. They subclass FieldBase and so import this
# module, which therefore exports them lazily (PEP 562): `from PyPATools.field import AnalyticQuadrupole` works
# like the other field classes, whichever of the two modules is imported first.

_ANALYTIC_EXPORTS = (
    "AnalyticQuadrupole", "ElectrostaticQuadrupole", "MagneticQuadrupole",
    "FringeProfile", "EngeProfile", "TabulatedProfile", "HardEdgeProfile", "profile_from_dict",
    "ENGE_PRESETS", "quadrupoles_from_spec", "quadrupole_system", "extract_quadrupole_profile",
    "maxwell_residuals", "beam_rigidity",
)


def __getattr__(name):
    if name in _ANALYTIC_EXPORTS:
        from .field_src import analytic_quadrupole
        return getattr(analytic_quadrupole, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_ANALYTIC_EXPORTS))


if __name__ == "__main__":
    # Basic tests
    print("Testing Field class...")

    # Test 0D field
    B_const = Field(label="Constant B", dim=0, field={'x': 0, 'y': 0, 'z': 1.0})
    print(B_const)
    print("B at origin:", B_const(np.array([0, 0, 0])))

    # Test field algebra
    B_double = 2.0 * B_const
    print("2*B at origin:", B_double(np.array([0, 0, 0])))

    # Test composite
    B1 = Field(dim=0, field={'x': 1, 'y': 0, 'z': 0})
    B2 = Field(dim=0, field={'x': 0, 'y': 1, 'z': 0})
    B_sum = B1 + B2
    print("B1 + B2 at origin:", B_sum(np.array([0, 0, 0])))

    # Test loading
    B3 = Field.from_file(filename=r"backup/uCyclo_v2_Midplane_Res1mm_400x400mm_CARBONCYCL.dat")
    print("B3 at origin:", B3(np.array([0, 0, 0])))
    # B3.plot()

    B4 = Field.from_file(filename=r"backup/uCyclo_v2_Midplane_Res0.5mm_400x400mm.comsol")
    print("B4 at origin:", B4(np.array([0, 0, 0])))
    # B4.plot()

    print("\nAll basic tests passed!")
