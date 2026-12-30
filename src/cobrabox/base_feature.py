from __future__ import annotations

import functools
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, Self, TypeVar, get_args, get_origin, overload

import xarray as xr

from .data import Data, SignalData, has_placeholder_time

# Type variable for generic features - allows subclasses to specify Data or SignalData
DataT = TypeVar("DataT", bound=Data)


_NO_PIPELINE_STEP = (
    "Cannot pipe a SplitterFeature directly into an AggregatorFeature — "
    "add at least one pipeline step in between."
)


@functools.cache
def _requires_real_time(feature_cls: type) -> bool:
    """True if ``feature_cls`` is declared ``BaseFeature[SignalData]`` (or a SignalData subclass).

    Per the project convention, that parameterisation means the feature *inherently*
    needs time-series structure. Features declared ``BaseFeature[Data]`` take the axis
    as a parameter and are free to work on 'window', 'freq', etc.
    """
    for klass in feature_cls.__mro__:
        for base in getattr(klass, "__orig_bases__", ()):
            if get_origin(base) is not BaseFeature:
                continue
            for arg in get_args(base):
                if isinstance(arg, type) and issubclass(arg, SignalData):
                    return True
    return False


@dataclass
class BaseFeature(ABC, Generic[DataT]):
    """Base class for all cobrabox features (Data → Data).

    Features are dataclasses that store configuration at initialization
    and implement transform logic in __call__.

    Type Parameters:
        DataT: The type of data this feature accepts. Defaults to Data (any data),
            but subclasses can narrow to SignalData for time-series features.
    """

    _is_cobrabox_feature: ClassVar[bool] = True
    output_type: ClassVar[type[Data] | None] = None
    """Output container type. None means same as input, Data means plain Data,
    SignalData means SignalData with time dimension."""

    @overload
    def __or__(self, other: SplitterFeature[Any]) -> _ChordBuilder[DataT]: ...

    @overload
    def __or__(self, other: BaseFeature[Any]) -> Pipeline[DataT]: ...

    def __or__(
        self, other: BaseFeature[Any] | SplitterFeature[Any]
    ) -> Pipeline[DataT] | _ChordBuilder[DataT]:
        """Enable pipe syntax: Feature1() | Feature2()"""
        if isinstance(other, SplitterFeature):
            return _ChordBuilder(split=other, upstream=(self,))
        return Pipeline(self, other)

    @abstractmethod
    def __call__(self, data: DataT) -> xr.DataArray | Data:
        """Apply the feature transformation. Subclasses implement this."""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a document dict (full cobrabox document with version metadata).

        The feature is wrapped as a one-element ``pipeline:``.
        Use :func:`cobrabox.serialization.serialize` for string output.
        """
        from cobrabox.serialization import _build_document

        return _build_document(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Reconstruct a feature from a document dict (as produced by :meth:`to_dict`).

        Expects a one-element pipeline document and returns the single feature.
        """
        from cobrabox.serialization import _parse_document

        pipeline = _parse_document(data)
        return pipeline.features[0]

    def to_yaml(self) -> str:
        """Serialize to a YAML string (full cobrabox document).

        The feature is wrapped as a one-element ``pipeline:``.
        """
        from cobrabox.serialization import serialize

        return serialize(self)

    @classmethod
    def from_yaml(cls, yaml_str: str) -> Self:
        """Reconstruct a feature from a YAML string (as produced by :meth:`to_yaml`).

        Expects a one-element pipeline document and returns the single feature.
        """
        from cobrabox.serialization import deserialize

        pipeline = deserialize(yaml_str)
        return pipeline.features[0]

    def apply(self, data: DataT) -> Data:
        """Apply feature and wrap result in Data with history tracking.

        Returns:
            Data: The output container. If output_type is set, returns that type.
                If output_type is None, returns the same type as input.

        Raises:
            ValueError: If this is a time-domain feature and the input's time axis is a
                placeholder left by an earlier feature that consumed the real one.
        """
        if _requires_real_time(type(self)) and has_placeholder_time(data):
            raise ValueError(
                f"Feature '{self.__class__.__name__}' operates on the time dimension, but "
                f"the input has no real time axis left: an earlier feature reduced it away "
                f"and a length-1 placeholder was inserted to keep the SignalData contract.\n"
                f"  history: {data.history}\n"
                f"Applying a time-domain feature here would silently return a degenerate "
                f"result (typically zeros) rather than a meaningful one. If you meant to "
                f"operate on another axis — e.g. the 'window' axis from ConcatAggregate — "
                f"use a feature that takes a dim argument, such as "
                f'cb.feature.Mean(dim="window").'
            )
        result = self(data)
        if not isinstance(result, (xr.DataArray, Data)):
            raise TypeError(
                f"Feature '{self.__class__.__name__}' must return "
                f"xarray.DataArray or Data, got {type(result)}"
            )
        # Determine output container class (None means same as input)
        output_cls = self.output_type if self.output_type is not None else type(data)
        return output_cls._copy_with_new_data(
            data, new_data=result, operation_name=self.__class__.__name__
        )


@dataclass
class SplitterFeature(ABC, Generic[DataT]):
    """Base class for features that split one Data into a stream of Data (Data → Iterator[Data]).

    Used for windowing operations. Subclasses implement __call__ as a generator.
    Supports | to begin building a Chord:

        SlidingWindow(10, 5) | LineLength() | MeanAggregate()  # → Chord

    Type Parameters:
        DataT: The type of data this feature accepts. Defaults to Data (any data),
            but subclasses can narrow to SignalData for time-series features.
    """

    _is_cobrabox_feature: ClassVar[bool] = True

    @abstractmethod
    def __call__(self, data: DataT) -> Iterator[Data]:
        """Yield one Data object per split (e.g. per window)."""

    def __or__(self, other: BaseFeature[Any]) -> _ChordBuilder[DataT]:
        """Start building a Chord: SplitterFeature | pipeline_step | AggregatorFeature."""
        if isinstance(other, AggregatorFeature):
            raise TypeError(_NO_PIPELINE_STEP)
        return _ChordBuilder(split=self, pipeline=other)


@dataclass
class AggregatorFeature(ABC):
    """Base class for features that fold a stream of Data into one (Iterable[Data] → Data).

    Used after windowed processing to combine per-window results.
    """

    _is_cobrabox_feature: ClassVar[bool] = True

    @abstractmethod
    def __call__(self, data: Data, stream: Iterator[Data]) -> Data:
        """Aggregate a stream of Data into a single Data.

        Args:
            data: Original Data before splitting (for metadata/history).
            stream: Iterator of per-window processed Data objects.
        """


class _ChordBuilder(Generic[DataT]):
    """Intermediate object produced by SplitterFeature | pipeline_step.

    Continue piping to extend the inner pipeline, or pipe into an
    AggregatorFeature to finalise the Chord:

        SlidingWindow(10, 5) | LineLength() | BandpassFilter(bands="eeg") | MeanAggregate()
        #                                                        ↑ finalises here

    Features piped in before the splitter are kept as ``upstream``; finalising then
    gives a Pipeline of those features followed by the Chord.
    """

    def __init__(
        self,
        split: SplitterFeature[Any],
        pipeline: BaseFeature[Any] | Pipeline[Any] | None = None,
        upstream: tuple[BaseFeature[Any], ...] = (),
    ) -> None:
        self.split = split
        self.pipeline = pipeline
        self.upstream = upstream

    @overload
    def __or__(self, other: AggregatorFeature) -> Chord[DataT] | Pipeline[DataT]: ...

    @overload
    def __or__(self, other: BaseFeature[Any]) -> _ChordBuilder[DataT]: ...

    def __or__(
        self, other: BaseFeature[Any] | AggregatorFeature
    ) -> _ChordBuilder[DataT] | Chord[DataT] | Pipeline[DataT]:
        if isinstance(other, AggregatorFeature):
            if self.pipeline is None:
                raise TypeError(_NO_PIPELINE_STEP)
            chord = Chord(split=self.split, pipeline=self.pipeline, aggregate=other)
            return Pipeline(*self.upstream, chord) if self.upstream else chord
        # Extend the inner pipeline
        if self.pipeline is None:
            new_pipeline = other
        elif isinstance(self.pipeline, Pipeline):
            new_pipeline = Pipeline(*self.pipeline.features, other)
        else:
            new_pipeline = Pipeline(self.pipeline, other)
        return _ChordBuilder(split=self.split, pipeline=new_pipeline, upstream=self.upstream)

    def apply(self, data: DataT) -> Data:
        # TODO: rewrite to more helpful and use-friendly errors, users might be stupid
        raise TypeError(
            "_ChordBuilder is incomplete — pipe into an AggregatorFeature to finalise the Chord.\n"
            "Example: SlidingWindow() | LineLength() | MeanAggregate()"
        )


@dataclass
class Chord(BaseFeature[DataT]):
    """Fan-out → map → fan-in composition.

    Splits input data with a SplitterFeature, applies a pipeline to each
    split lazily, then aggregates all results with an AggregatorFeature.

    Can be constructed explicitly or via pipe syntax:

        SlidingWindow(10, 5) | LineLength() | MeanAggregate()

    Example:
        >>> chord = SlidingWindow(100, 50) | BandpassFilter(bands="eeg") | MeanAggregate()
        >>> result = chord.apply(data)

    Type Parameters:
        DataT: The type of data this chord accepts. Inherited from the splitter.
    """

    split: SplitterFeature[DataT]
    pipeline: BaseFeature[Any] | Pipeline[Any]
    aggregate: AggregatorFeature

    def __call__(self, data: DataT) -> Data:
        stream = self.split(data)
        processed = (self.pipeline.apply(w) for w in stream)
        return self.aggregate(data, processed)


class Pipeline(list[BaseFeature[DataT]], Generic[DataT]):
    """Sequential pipeline of features using pipe syntax.

    Type Parameters:
        DataT: The type of data this pipeline accepts.
    """

    features: tuple[BaseFeature[Any], ...]

    def __init__(self, *features: BaseFeature[Any]) -> None:
        super().__init__(features)
        self.features = features

    @overload
    def __or__(self, other: SplitterFeature[Any]) -> _ChordBuilder[DataT]: ...

    @overload
    def __or__(self, other: BaseFeature[Any]) -> Pipeline[DataT]: ...

    def __or__(
        self, other: BaseFeature[Any] | SplitterFeature[Any]
    ) -> Pipeline[DataT] | _ChordBuilder[DataT]:
        """Enable chaining: pipeline | AnotherFeature()"""
        if isinstance(other, SplitterFeature):
            return _ChordBuilder(split=other, upstream=self.features)
        return Pipeline(*self.features, other)

    def apply(self, data: DataT) -> Data:
        """Apply all features in sequence."""
        result: Data = data
        for feature in self.features:
            result = feature.apply(result)
        return result

    def __call__(self, data: DataT) -> Data:
        """Allow pipeline(data) syntax."""
        return self.apply(data)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a document dict (full cobrabox document with version metadata)."""
        from cobrabox.serialization import _build_document

        return _build_document(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Pipeline[Any]:
        """Reconstruct a Pipeline from a document dict (as produced by :meth:`to_dict`)."""
        from cobrabox.serialization import _parse_document

        return _parse_document(data)

    def to_yaml(self) -> str:
        """Serialize to a YAML string (full cobrabox document)."""
        from cobrabox.serialization import serialize

        return serialize(self)

    @classmethod
    def from_yaml(cls, yaml_str: str) -> Pipeline[Any]:
        """Reconstruct a Pipeline from a YAML string (as produced by :meth:`to_yaml`)."""
        from cobrabox.serialization import deserialize

        return deserialize(yaml_str)
