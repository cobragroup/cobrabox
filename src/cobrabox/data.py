from __future__ import annotations

import copy
from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, Literal, overload

if TYPE_CHECKING:
    from rich.console import Console, ConsoleOptions, RenderResult

import numpy as np
import pandas as pd
import xarray as xr

TIME_PLACEHOLDER_ATTR = "cobrabox_time_placeholder"
"""Marks a singleton 'time' axis fabricated by :meth:`SignalData._copy_with_new_data`
after a feature consumed the real one. Not a time axis you can compute over."""

METADATA_FIELDS: tuple[str, ...] = ("subjectID", "groupID", "condition", "runID")
"""Identity metadata carried by every :class:`Data`, in display order.

The single source of truth for this list. Every site that rebuilds a ``Data`` — the
two branches of :meth:`Data._copy_with_new_data` and the aggregators in
``windowing/`` — derives the fields it must carry from here, so adding a field does
not mean hunting down each of them. ``Dataset`` also reads it to decide what
:meth:`~cobrabox.Dataset.filter` and :meth:`~cobrabox.Dataset.groupby` accept.

``sampling_rate``, ``history`` and ``extra`` are deliberately excluded: they are not
identity, and each is merged by its own rule.
"""


def _metadata_of(data: Data) -> dict[str, Any]:
    """Return *data*'s identity metadata as constructor keyword arguments."""
    return {field: getattr(data, field) for field in METADATA_FIELDS}


def has_placeholder_time(data: Data) -> bool:
    """True if ``data``'s time axis is a fabricated placeholder, not real time.

    A feature that reduces over time (``LineLength``, ``Nonreversibility``, ...) leaves
    behind a length-1 'time' axis so the ``SignalData`` contract still holds. Computing
    along that axis is meaningless — it yields zeros or NaNs rather than an error.
    """
    xr_data = data.data
    return (
        "time" in xr_data.dims
        and xr_data.sizes["time"] == 1
        and bool(xr_data.attrs.get(TIME_PLACEHOLDER_ATTR, False))
    )


class Data:
    """Container for labelled multidimensional data.

    Immutable container wrapping xarray.DataArray with metadata attributes.
    This is the most general data container with no assumptions about dimensions.
    For time-series data, use SignalData subclass instead.

    Optional dimensions (examples):
        - time: Temporal dimension
        - space: Spatial dimension (electrode/voxel)
        - spaceX, spaceY, spaceZ: Additional spatial dimensions
        - run_index: Run/block index
        - window_index: Window index (e.g., from sliding window)
        - band_index: Frequency band index

    Metadata attributes:
        - subjectID: Subject identifier
        - groupID: Group identifier
        - condition: Experimental condition
        - runID: Recording identifier, distinguishing repeats within a subject
        - history: List of operations applied (automatically maintained)
        - extra: User-defined dict for additional fields and arrays (any values)

    Data type handling:
        - Integer and float inputs are cast to float64
        - Complex inputs (e.g., from Hilbert transform) are preserved as complex128

    Note:
        This class is immutable. To create modified versions, use methods that
        return new Data instances (e.g., features create new Data objects).
    """

    __slots__ = ("_data", "_extra", "_frozen", "_has_time")

    def __init__(
        self,
        data: xr.DataArray,
        sampling_rate: float | None = None,
        subjectID: str | None = None,
        groupID: str | None = None,
        condition: str | None = None,
        runID: str | None = None,
        history: list[str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Initialize Data.

        Args:
            data: xarray DataArray with arbitrary dimensions
            sampling_rate: Sampling rate in Hz (only meaningful for time-series data)
            subjectID: Subject identifier
            groupID: Group identifier
            condition: Experimental condition
            runID: Recording identifier within a subject
            history: List of operation names applied (default: empty list)
            extra: Optional dict for additional fields and arrays (e.g. xr.DataArray, scalars)
        """
        if sampling_rate is not None and sampling_rate <= 0:
            raise ValueError("sampling_rate must be positive when provided")

        # Track if this data has a time dimension
        self._has_time = "time" in data.dims

        # Store xarray DataArray: preserve complex, convert int/float to float64
        if np.iscomplexobj(data.values):
            self._data = data.astype(np.complex128)
        else:
            self._data = data.astype(np.float64)

        # Store metadata in xarray attrs for persistence
        attrs = dict(data.attrs) if data.attrs else {}

        if subjectID is not None:
            attrs["subjectID"] = subjectID
        if groupID is not None:
            attrs["groupID"] = groupID
        if condition is not None:
            attrs["condition"] = condition
        if runID is not None:
            attrs["runID"] = runID

        # Initialize history if not provided
        if history is None:
            history = []
        attrs["history"] = history

        # Sampling rate: use provided value only if data has time dimension
        if sampling_rate is not None:
            if self._has_time:
                attrs["sampling_rate"] = sampling_rate
            # Silently ignore sampling_rate for non-time data
        elif self._has_time:
            # Try to infer from time coordinates only if time dimension exists
            inferred = self._infer_sampling_rate(data)
            if inferred is not None:
                attrs["sampling_rate"] = inferred

        # Update attrs
        self._data = self._data.assign_attrs(attrs)

        # User-defined extra fields and arrays (frozen copy)
        self._extra = dict(extra) if extra else {}
        self._frozen = True  # Mark as frozen after initialization

    @classmethod
    def from_numpy(
        cls,
        arr: np.ndarray,
        dims: list[Hashable],
        *,
        sampling_rate: float | None = None,
        subjectID: str | None = None,
        groupID: str | None = None,
        condition: str | None = None,
        runID: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Data:
        """Create a Data object from a numpy array.

        Creates a general Data container. For time-series data, use
        SignalData.from_numpy() which provides additional validation.

        Args:
            arr: Numpy array with arbitrary shape
            dims: Dimension names matching array shape
            sampling_rate: Sampling rate in Hz (only used if 'time' in dims)
            subjectID: Subject identifier
            groupID: Group identifier
            condition: Experimental condition
            runID: Recording identifier within a subject
            extra: Optional extra dict

        Returns:
            Data instance

        Raises:
            ValueError: If dims length doesn't match array ndim
        """
        arr = np.asarray(arr)

        if len(dims) != arr.ndim:
            raise ValueError("dims length must match array ndim")

        coords: dict[str, Any] = {}

        # Only create time coordinates if time dimension is present
        if "time" in dims:
            time_axis = dims.index("time")
            if sampling_rate is not None and sampling_rate > 0:
                coords["time"] = np.arange(arr.shape[time_axis], dtype=float) / sampling_rate
            else:
                coords["time"] = np.arange(arr.shape[time_axis], dtype=float)

        data = xr.DataArray(arr, dims=dims, coords=coords)
        return cls(
            data=data,
            sampling_rate=sampling_rate,
            subjectID=subjectID,
            groupID=groupID,
            condition=condition,
            runID=runID,
            extra=extra,
        )

    @classmethod
    def from_xarray(
        cls,
        ar: xr.DataArray,
        *,
        sampling_rate: float | None = None,
        subjectID: str | None = None,
        groupID: str | None = None,
        condition: str | None = None,
        runID: str | None = None,
        history: list[str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Data:
        """Create a Data object from an xarray DataArray.

        Creates a general Data container with arbitrary dimensions.
        For time-series data with validation, use SignalData.from_xarray().

        Args:
            ar: xarray DataArray with dims (time, space) and optional coords.
            sampling_rate: Sampling rate in Hz. If not provided, inferred from
                time coordinates when they represent time in seconds.
            subjectID: Subject identifier.
            groupID: Group identifier.
            condition: Experimental condition.
            runID: Recording identifier within a subject.
            history: List of operation names applied.
            extra: Optional extra dict.

        Returns:
            Data instance

        Example:
            >>> ar = xr.DataArray(...)
            >>> ds = cb.from_xarray(ar)
        """
        return cls(
            data=ar,
            sampling_rate=sampling_rate,
            subjectID=subjectID,
            groupID=groupID,
            condition=condition,
            runID=runID,
            history=history,
            extra=extra,
        )

    @property
    def data(self) -> xr.DataArray:
        """Access underlying xarray DataArray."""
        return self._data

    @property
    def xarr(self) -> xr.DataArray:
        """Access underlying xarray DataArray (alias for `.data`).

        Prefer this over `.data` when the reader may not know whether they're
        holding a `Data` object or an `xarray.DataArray` — `.data.data` for the
        underlying numpy array reads as a typo, while `.xarr.data` (or `.numpy`)
        makes the intent explicit. See GH #112.
        """
        return self._data

    @property
    def numpy(self) -> np.ndarray:
        """Access underlying numpy array directly, without copying.

        Equivalent to `.xarr.data` / `.data.data`, provided as a transparent
        shortcut. See GH #112.
        """
        return self._data.data

    @property
    def shape(self) -> tuple[int, ...]:
        """Length of each dimension, in dimension order, as numpy has it.

        Shortcut for `.data.shape`, so you don't need to reach into xarray for
        the most common question asked of a container. Pair with `.dims` to
        learn which name goes with which length, or use `.sizes` to get both
        at once. See GH #119.

        Example:
            >>> import numpy as np
            >>> import cobrabox as cb
            >>> d = cb.Data.from_numpy(np.zeros((4, 200)), dims=["space", "time"])
            >>> d.shape
            (4, 200)
        """
        return self._data.shape

    @property
    def size(self) -> int:
        """Total number of elements, as numpy has it.

        Shortcut for `.data.size`. Note this is the element *count* — for the
        per-dimension lengths use `.shape` or `.sizes`. See GH #119.

        Example:
            >>> import numpy as np
            >>> import cobrabox as cb
            >>> d = cb.Data.from_numpy(np.zeros((4, 200)), dims=["space", "time"])
            >>> d.size
            800
        """
        return self._data.size

    @property
    def dims(self) -> tuple[Hashable, ...]:
        """Dimension names, in the order they appear in `.shape`.

        Shortcut for `.data.dims`. See GH #119.

        Example:
            >>> import numpy as np
            >>> import cobrabox as cb
            >>> d = cb.Data.from_numpy(np.zeros((4, 200)), dims=["space", "time"])
            >>> d.dims
            ('space', 'time')
        """
        return self._data.dims

    @property
    def sizes(self) -> dict[Hashable, int]:
        """Mapping of dimension name to its length.

        Shortcut for `dict(.data.sizes)` — the xarray view of the shape, where
        each length is labelled. Returns a plain dict, so mutating it has no
        effect on this (immutable) container. See GH #119.

        Example:
            >>> import numpy as np
            >>> import cobrabox as cb
            >>> d = cb.Data.from_numpy(np.zeros((4, 200)), dims=["space", "time"])
            >>> d.sizes
            {'space': 4, 'time': 200}
        """
        return dict(self._data.sizes)

    @property
    def subjectID(self) -> str | None:
        """Subject identifier."""
        return self._data.attrs.get("subjectID")

    def _infer_sampling_rate(self, data: xr.DataArray) -> float | None:
        """Infer sampling rate from time coordinates.

        Returns sampling rate in Hz if time coordinates represent time in seconds
        and are evenly spaced. Returns None if time coordinates are indices or
        cannot be inferred.
        """
        # Check if already stored in attrs (for backwards compatibility)
        if "sampling_rate" in data.attrs:
            return data.attrs.get("sampling_rate")

        # Only infer if time dimension exists
        if "time" not in data.dims:
            return None

        # Try to infer from time coordinates
        time_coords = data.coords["time"]

        # Need at least 2 points to compute delta
        if len(time_coords) < 2:
            return None

        # Convert to numpy array for computation
        time_values = np.asarray(time_coords)

        # Check if evenly spaced (within tolerance)
        deltas = np.diff(time_values)
        if len(deltas) == 0:
            return None

        # Check if deltas are approximately equal (within 1% tolerance)
        mean_delta = np.mean(deltas)
        if mean_delta <= 0:
            return None

        # If deltas vary significantly, time might not be evenly sampled
        if np.std(deltas) / mean_delta > 0.01:
            return None

        # If time values look like plain indices (0, 1, 2, ...), don't infer sampling rate.
        if np.allclose(time_values, np.arange(len(time_values), dtype=float)):
            return None

        # Compute sampling rate: 1 / delta_time (assuming time is in seconds)
        sampling_rate = 1.0 / mean_delta

        return float(sampling_rate)

    @property
    def sampling_rate(self) -> float | None:
        """Sampling rate in Hz.

        Returns None if data has no time dimension or if sampling rate
        was not provided and could not be inferred.
        """
        return self._data.attrs.get("sampling_rate")

    @property
    def groupID(self) -> str | None:
        """Group identifier."""
        return self._data.attrs.get("groupID")

    @property
    def condition(self) -> str | None:
        """Experimental condition."""
        return self._data.attrs.get("condition")

    @property
    def runID(self) -> str | None:
        """Recording identifier, distinguishing repeated recordings of one subject.

        Long-term monitoring datasets yield many recordings per subject — 39 for one
        Zurich subject, 295 hourly segments for Swiss ID01 — so ``subjectID`` alone
        does not identify a recording. BIDS calls this ``run``; where a dataset is
        really splitting one continuous recording into segments, this holds the
        segment index.
        """
        return self._data.attrs.get("runID")

    @property
    def history(self) -> list[str]:
        """List of operations applied to this dataset."""
        return self._data.attrs.get("history", [])

    @property
    def extra(self) -> dict[str, Any]:
        """User-defined additional fields and arrays.

        Returns a copy of the extra dict. To add fields, create a new Data object
        with updated extra dict.
        """
        return self._extra.copy()

    def __setattr__(self, name: str, value: Any) -> None:
        """Prevent modification of attributes after initialization."""
        if hasattr(self, "_frozen") and self._frozen:
            raise AttributeError(
                f"Cannot modify attribute '{name}'. Data is immutable. "
                f"Create a new Data instance instead."
            )
        super().__setattr__(name, value)

    def __copy__(self) -> Data:
        """Shallow copy — produces a new instance with the same underlying data."""
        return self._copy_slots(copy.copy)

    def __deepcopy__(self, memo: dict[int, Any]) -> Data:
        """Deep copy — produces a new instance with independent copies of all data."""
        new = self._copy_slots(lambda v: copy.deepcopy(v, memo))
        memo[id(self)] = new
        return new

    def _copy_slots(self, copy_fn: Any) -> Data:
        """Create a new instance by copying all slots (and __dict__) via *copy_fn*.

        Sets ``_frozen`` last so the immutability guard does not fire during
        reconstruction.  Works for ``Data`` and all subclasses.
        """
        cls = type(self)
        new = object.__new__(cls)
        # Subclasses that don't define __slots__ get a __dict__; copy it first.
        if hasattr(self, "__dict__"):
            new.__dict__.update({k: copy_fn(v) for k, v in self.__dict__.items()})
        # Copy every slot from the full MRO, skipping _frozen until the end.
        for klass in cls.__mro__:
            for slot in getattr(klass, "__slots__", ()):
                if slot == "_frozen":
                    continue
                try:
                    object.__setattr__(new, slot, copy_fn(getattr(self, slot)))
                except AttributeError:
                    pass  # slot exists in class but not yet set on this instance
        object.__setattr__(new, "_frozen", True)
        return new

    def __repr__(self) -> str:
        cls = type(self).__name__
        shape = tuple(self._data.shape)
        dims = list(self._data.dims)
        parts = [f"shape={shape}", f"dims={dims}"]
        if self.sampling_rate is not None:
            parts.append(f"sr={self.sampling_rate}")
        if self.subjectID is not None:
            parts.append(f"subject={self.subjectID!r}")
        if self._extra:
            parts.append(f"extra={list(self._extra.keys())!r}")
        return f"{cls}({', '.join(parts)})"

    def __str__(self) -> str:
        cls = type(self).__name__
        shape = tuple(self._data.shape)
        dims = list(self._data.dims)
        lines = [f"{cls}  shape={shape}  dims={dims}"]
        lines.append(f"  subjectID : {self.subjectID}")
        lines.append(f"  groupID   : {self.groupID}")
        lines.append(f"  condition : {self.condition}")
        lines.append(f"  runID     : {self.runID}")
        if self.sampling_rate is not None:
            lines.append(f"  sr        : {self.sampling_rate} Hz")
        lines.append(f"  history   : {self.history}")
        lines.append(f"  extra     : {self.extra}")
        return "\n".join(lines)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        from rich.panel import Panel
        from rich.table import Table

        cls = type(self).__name__
        shape = tuple(self._data.shape)
        dims = list(self._data.dims)

        table = Table(box=None, show_header=False, padding=(0, 1))
        table.add_column(style="dim", no_wrap=True)
        table.add_column()
        table.add_row("subjectID", str(self.subjectID))
        table.add_row("groupID", str(self.groupID))
        table.add_row("condition", str(self.condition))
        table.add_row("runID", str(self.runID))
        if self.sampling_rate is not None:
            table.add_row("sr", f"{self.sampling_rate} Hz")
        table.add_row("history", str(self.history))
        table.add_row("extra", str(self.extra))

        yield Panel(table, title=f"[bold]{cls}[/bold]  shape={shape}  dims={dims}")

    @overload
    def to_numpy(self) -> np.ndarray: ...
    @overload
    def to_numpy(self, style: Literal["default"]) -> np.ndarray: ...
    @overload
    def to_numpy(
        self, style: Literal["gorkastyle"]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
    def to_numpy(
        self, style: str = "default"
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert data to numpy arrays.

        Args:
            style: Output style. ``"default"`` returns only data values.
                ``"gorkastyle"`` returns a tuple
                ``(time, space, labels)`` as separate arrays.

        Returns:
            Either the raw data array, or ``(time, space, labels)``.

        Raises:
            ValueError: If style is unknown or if "gorkastyle" is used
                without required dimensions.
        """
        if style == "default":
            return self._data.to_numpy()
        if style == "gorkastyle":
            if "time" not in self._data.dims:
                raise ValueError("gorkastyle requires 'time' dimension")
            if "space" not in self._data.dims:
                raise ValueError("gorkastyle requires 'space' dimension")
            time = np.asarray(self._data.coords["time"].values)
            space = np.asarray(self._data.coords["space"].values)
            labels = np.asarray(self._data.values)
            return time, space, labels
        raise ValueError("Unknown style. Expected 'default' or 'gorkastyle'.")

    def to_pandas(self, name: str | None = None) -> pd.DataFrame:
        """Convert to pandas DataFrame.

        Returns:
            pandas DataFrame with MultiIndex from dimensions
        """
        return self._data.to_dataframe(name=name or "data")

    def _copy_with_new_data(
        self,
        new_data: xr.DataArray | Data,
        operation_name: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Data:
        """Create a new Data object with updated data, preserving metadata.

        Internal method used by feature wrapper to create new Data objects.
        Can merge metadata from a returned Data object, only replacing fields that are
        defined in the returned Data object.

        Args:
            new_data: New xarray DataArray or Data object to merge
            operation_name: Name of operation to append to history
            extra: Optional extra dict to merge in

        Returns:
            New Data instance with preserved/merged metadata
        """
        # Handle both DataArray and Data returns
        if isinstance(new_data, Data):
            # Extract DataArray from returned Data
            result_data = new_data.data

            # Merge metadata: use values from returned Data only if they're defined
            # (not None), otherwise keep original values
            merged_metadata = {}
            for field in METADATA_FIELDS:
                returned = getattr(new_data, field)
                merged_metadata[field] = returned if returned is not None else getattr(self, field)

            # Merge history: combine both histories, then append operation name.
            # A Data derived from self (e.g. by an aggregator) already starts with
            # self's history, so prepending it again would duplicate it.
            merged_history = list(new_data.history)
            if merged_history[: len(self.history)] != self.history:
                merged_history = list(self.history) + merged_history
            if operation_name:
                merged_history.append(operation_name)

            # Merge extra: combine dicts (later overrides)
            merged_extra = {**self._extra, **new_data._extra}
            if extra is not None:
                merged_extra.update(extra)
        else:
            # Original behavior: just DataArray
            result_data = new_data

            # Preserve all metadata from self
            merged_metadata = _metadata_of(self)

            # Update history
            merged_history = list(self.history)
            if operation_name:
                merged_history.append(operation_name)

            # Preserve extra
            if extra is None:
                merged_extra = dict(self._extra)
            else:
                merged_extra = {**self._extra, **extra}

        # Strip sampling_rate from attrs if result has no time dimension
        # (sampling_rate is meaningless without time)
        if "time" not in result_data.dims and "sampling_rate" in result_data.attrs:
            result_data = result_data.copy()
            result_data.attrs = {k: v for k, v in result_data.attrs.items() if k != "sampling_rate"}

        return Data(data=result_data, **merged_metadata, history=merged_history, extra=merged_extra)


class SignalData(Data):
    """Container for time-series data with mandatory time dimension.

    SignalData extends Data with the requirement that data must have
    a 'time' dimension. This is appropriate for EEG, fMRI, and other
    time-series data where temporal ordering matters.

    Mandatory dimensions:
        - time: Temporal dimension

    Optional dimensions (examples):
        - space: Spatial dimension (electrode/voxel)
        - spaceX, spaceY, spaceZ: Additional spatial dimensions
        - run_index: Run/block index
        - window_index: Window index (e.g., from sliding window)
        - band_index: Frequency band index

    Metadata attributes:
        - subjectID: Subject identifier
        - sampling_rate: Sampling rate in Hz (inferred from time coordinates when possible)
        - groupID: Group identifier
        - condition: Experimental condition
        - runID: Recording identifier, distinguishing repeats within a subject
        - history: List of operations applied (automatically maintained)
        - extra: User-defined dict for additional fields and arrays (any values)

    Note:
        This class is immutable. To create modified versions, use methods that
        return new Data instances (e.g., features create new Data objects).
    """

    def __init__(
        self,
        data: xr.DataArray,
        sampling_rate: float | None = None,
        subjectID: str | None = None,
        groupID: str | None = None,
        condition: str | None = None,
        runID: str | None = None,
        history: list[str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Initialize SignalData.

        Args:
            data: xarray DataArray with at least 'time' dimension
            sampling_rate: Sampling rate in Hz. If not provided, inferred from
                time coordinates when they represent time in seconds.
            subjectID: Subject identifier
            groupID: Group identifier
            condition: Experimental condition
            runID: Recording identifier within a subject
            history: List of operation names applied (default: empty list)
            extra: Optional dict for additional fields and arrays

        Raises:
            ValueError: If data does not have 'time' dimension
        """
        # Validate mandatory time dimension
        if "time" not in data.dims:
            raise ValueError("SignalData must have 'time' dimension")

        # optimisation: time dimension is always last for SignalData
        data = data.transpose(..., "time")

        super().__init__(
            data=data,
            sampling_rate=sampling_rate,
            subjectID=subjectID,
            groupID=groupID,
            condition=condition,
            runID=runID,
            history=history,
            extra=extra,
        )

    @classmethod
    def from_numpy(
        cls,
        arr: np.ndarray,
        dims: list[Hashable],
        *,
        sampling_rate: float | None = None,
        subjectID: str | None = None,
        groupID: str | None = None,
        condition: str | None = None,
        runID: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> SignalData:
        """Create a SignalData object from a numpy array.

        Requires at least 1 dimension and that resulting dims include 'time'.

        Args:
            arr: Numpy array
            dims: Dimension names matching array shape, must include 'time'
            sampling_rate: Sampling rate in Hz
            subjectID: Subject identifier
            groupID: Group identifier
            condition: Experimental condition
            runID: Recording identifier within a subject
            extra: Optional extra dict

        Returns:
            SignalData instance

        Raises:
            ValueError: If dims doesn't include 'time' or dims length mismatch
        """
        arr = np.asarray(arr)

        if "time" not in dims:
            raise ValueError("dims must include 'time' for SignalData")

        time_axis = dims.index("time")

        coords: dict[str, Any] = {}
        if sampling_rate is not None and sampling_rate > 0:
            coords["time"] = np.arange(arr.shape[time_axis], dtype=float) / sampling_rate
        else:
            coords["time"] = np.arange(arr.shape[time_axis], dtype=float)

        data = xr.DataArray(arr, dims=dims, coords=coords)
        return cls(
            data=data,
            sampling_rate=sampling_rate,
            subjectID=subjectID,
            groupID=groupID,
            condition=condition,
            runID=runID,
            extra=extra,
        )

    @classmethod
    def from_xarray(
        cls,
        ar: xr.DataArray,
        *,
        sampling_rate: float | None = None,
        subjectID: str | None = None,
        groupID: str | None = None,
        condition: str | None = None,
        runID: str | None = None,
        history: list[str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> SignalData:
        """Create a SignalData object from an xarray DataArray.

        The DataArray must have 'time' dimension. Time coordinates
        should be in seconds if you want sampling_rate to be inferred.

        Args:
            ar: xarray DataArray with 'time' dimension
            sampling_rate: Sampling rate in Hz. If not provided, inferred from
                time coordinates when they represent time in seconds.
            subjectID: Subject identifier
            groupID: Group identifier
            condition: Experimental condition
            runID: Recording identifier within a subject
            history: List of operation names applied
            extra: Optional extra dict

        Returns:
            SignalData instance

        Raises:
            ValueError: If DataArray doesn't have 'time' dimension

        Example:
            >>> ar = xr.DataArray(...)
            >>> ds = SignalData.from_xarray(ar)
        """
        return cls(
            data=ar,
            sampling_rate=sampling_rate,
            subjectID=subjectID,
            groupID=groupID,
            condition=condition,
            runID=runID,
            history=history,
            extra=extra,
        )

    def _copy_with_new_data(
        self,
        new_data: xr.DataArray | Data,
        operation_name: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> SignalData:
        """Override to add singleton time dimension if result lacks it.

        SignalData requires a time dimension, so if the feature result doesn't
        have one, we add a singleton time dimension to preserve the SignalData
        contract while allowing features to reduce over time.
        """
        # Get the result from parent class (which returns Data, not SignalData)
        result = super()._copy_with_new_data(new_data, operation_name, extra)

        # If result already has time dimension, return as-is (but as SignalData)
        if "time" in result.data.dims:
            result_data = result.data
            # A multi-sample time axis is real by definition — drop any inherited flag.
            if result_data.sizes["time"] > 1 and TIME_PLACEHOLDER_ATTR in result_data.attrs:
                result_data = result_data.copy()
                result_data.attrs = {
                    k: v for k, v in result_data.attrs.items() if k != TIME_PLACEHOLDER_ATTR
                }
            return SignalData(
                data=result_data,
                sampling_rate=result.sampling_rate,
                **_metadata_of(result),
                history=result.history,
                extra=result.extra,
            )

        # Add singleton time dimension. This axis is fabricated purely to satisfy the
        # SignalData contract — the feature consumed the real time axis — so flag it.
        # BaseFeature.apply refuses to run time-domain features on a flagged axis rather
        # than letting them compute a degenerate result over a single sample.
        result_data = result.data
        original_sampling_rate = self.sampling_rate
        if original_sampling_rate is not None:
            # Store sampling_rate in attrs so it doesn't need to be inferred
            result_attrs = dict(result_data.attrs) if result_data.attrs else {}
            result_attrs["sampling_rate"] = original_sampling_rate
            result_attrs[TIME_PLACEHOLDER_ATTR] = True
            result_data = result_data.assign_attrs(result_attrs)
            # Use proper time coordinate for consistency
            time_delta = 1.0 / original_sampling_rate
            result_data = result_data.expand_dims("time", axis=-1).assign_coords(time=[time_delta])
        else:
            # Fallback: use a small time value that suggests 100 Hz
            result_attrs = dict(result_data.attrs) if result_data.attrs else {}
            result_attrs["sampling_rate"] = 100.0
            result_attrs[TIME_PLACEHOLDER_ATTR] = True
            result_data = result_data.assign_attrs(result_attrs)
            result_data = result_data.expand_dims("time", axis=-1).assign_coords(time=[0.01])

        return SignalData(
            data=result_data,
            sampling_rate=result.sampling_rate,
            **_metadata_of(result),
            history=result.history,
            extra=result.extra,
        )


class EEG(SignalData):
    """EEG data container.

    EEG is a time-series signal data type with mandatory time dimension.
    Typically also includes 'space' dimension representing electrodes/channels.

    Args:
        ref_channel: The reference used for this recording. One of:

            * ``None``        — reference unspecified (default).
            * ``'average'``   — common average reference.
            * ``'bipolar'``   — channels are already bipolar (re-referenced
              against adjacent electrodes).
            * any channel name that appears in the ``'space'`` coordinate —
              single-electrode reference.

    Raises:
        ValueError: If ``ref_channel`` is not ``None``, ``'average'``,
            ``'bipolar'``, or a channel present in the ``'space'`` coordinate.
    """

    def __init__(
        self,
        data: xr.DataArray,
        sampling_rate: float | None = None,
        subjectID: str | None = None,
        groupID: str | None = None,
        condition: str | None = None,
        runID: str | None = None,
        history: list[str] | None = None,
        extra: dict[str, Any] | None = None,
        ref_channel: str | None = None,
    ) -> None:
        super().__init__(
            data=data,
            sampling_rate=sampling_rate,
            subjectID=subjectID,
            groupID=groupID,
            condition=condition,
            runID=runID,
            history=history,
            extra=extra,
        )
        _RESERVED = {"average", "bipolar"}
        if ref_channel is not None and ref_channel not in _RESERVED:
            space_coords = list(data.coords["space"].values) if "space" in data.coords else []
            if ref_channel not in space_coords:
                raise ValueError(
                    f"ref_channel {ref_channel!r} must be 'average', "
                    f"'bipolar', or one of the space coords: {space_coords}."
                )
        object.__setattr__(self, "ref_channel", ref_channel)


class FMRI(SignalData):
    """fMRI data container.

    FMRI is a time-series signal data type with mandatory time dimension.
    Typically also includes spatial dimensions representing voxels.
    """
