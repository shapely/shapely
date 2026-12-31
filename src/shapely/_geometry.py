import warnings
from collections.abc import Iterable
from enum import IntEnum
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from shapely import _geometry_helpers, lib
from shapely._enum import ParamEnum
from shapely.decorators import (
    deprecate_positional,
    requires_geos,
)
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
)
from shapely.geometry.base import BaseGeometry, BaseMultipartGeometry

__all__ = [
    "BaseGeometryType",
    "GeometryType",
    "collection_extract",
    "force_2d",
    "force_3d",
    "get_coordinate_dimension",
    "get_dimensions",
    "get_exterior_ring",
    "get_geometry",
    "get_interior_ring",
    "get_m",
    "get_num_coordinates",
    "get_num_geometries",
    "get_num_interior_rings",
    "get_num_points",
    "get_parts",
    "get_point",
    "get_precision",
    "get_rings",
    "get_segments",
    "get_srid",
    "get_type_id",
    "get_x",
    "get_y",
    "get_z",
    "set_precision",
    "set_srid",
]


class GeometryType(IntEnum):
    """The enumeration of GEOS geometry types."""

    MISSING = -1
    POINT = 0
    LINESTRING = 1
    LINEARRING = 2
    POLYGON = 3
    MULTIPOINT = 4
    MULTILINESTRING = 5
    MULTIPOLYGON = 6
    GEOMETRYCOLLECTION = 7


class BaseGeometryType(ParamEnum):
    """The enumeration of base geometry types for collection extraction.

    Attributes
    ----------
    ALL : int
        Value 0, representing all geometry types.
    POINTS : int
        Value 1, representing point geometries.
    LINES : int
        Value 2, representing line geometries.
    POLYGONS : int
        Value 3, representing polygon geometries.
    """

    ALL = 0
    POINTS = 1
    LINES = 2
    POLYGONS = 3

    @property
    def geometrytypes(self) -> tuple:
        """Return the Shapely geometry classes for this base geometry type.

        Returns
        -------
        tuple
            Tuple of Shapely geometry classes (e.g., ``(Point, MultiPoint)``).
        """
        return {
            BaseGeometryType.POINTS: (Point, MultiPoint),
            BaseGeometryType.LINES: (LineString, MultiLineString),
            BaseGeometryType.POLYGONS: (Polygon, MultiPolygon),
        }[self]

    @property
    def geometrytype_ids(self) -> tuple:
        """Return the GEOS type IDs for this base geometry type.

        Returns
        -------
        tuple
            Tuple of GEOS geometry type ID integers.
        """
        return {
            BaseGeometryType.ALL: tuple(t.value for t in GeometryType if t.value >= 0),
            BaseGeometryType.POINTS: (
                GeometryType.POINT.value,
                GeometryType.MULTIPOINT.value,
            ),
            BaseGeometryType.LINES: (
                GeometryType.LINESTRING.value,
                GeometryType.MULTILINESTRING.value,
            ),
            BaseGeometryType.POLYGONS: (
                GeometryType.POLYGON.value,
                GeometryType.MULTIPOLYGON.value,
            ),
        }[self]

    @property
    def to_multitype(self) -> type:
        """Return the multi geometry class for this base geometry type.

        Returns
        -------
        type
            The multi geometry class (e.g., ``MultiPoint``, ``MultiLineString``,
            ``MultiPolygon``).
        """
        return {
            BaseGeometryType.POINTS: MultiPoint,
            BaseGeometryType.LINES: MultiLineString,
            BaseGeometryType.POLYGONS: MultiPolygon,
        }[self]

    @property
    def to_singletype(self) -> type:
        """Return the single geometry class for this base geometry type.

        Returns
        -------
        type
            The single geometry class (e.g., ``Point``, ``LineString``,
            ``Polygon``).
        """
        return {
            BaseGeometryType.POINTS: Point,
            BaseGeometryType.LINES: LineString,
            BaseGeometryType.POLYGONS: Polygon,
        }[self]


# generic


def get_type_id(geometry, **kwargs):
    """Return the type ID of a geometry.

    Possible values are:

    - None (missing) is -1
    - POINT is 0
    - LINESTRING is 1
    - LINEARRING is 2
    - POLYGON is 3
    - MULTIPOINT is 4
    - MULTILINESTRING is 5
    - MULTIPOLYGON is 6
    - GEOMETRYCOLLECTION is 7

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the type ID of.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    GeometryType

    Examples
    --------
    >>> import shapely
    >>> from shapely import LineString, Point
    >>> shapely.get_type_id(LineString([(0, 0), (1, 1), (2, 2), (3, 3)]))
    1
    >>> shapely.get_type_id([Point(1, 2), Point(2, 3)]).tolist()
    [0, 0]

    """
    return lib.get_type_id(geometry, **kwargs)


def get_dimensions(geometry, **kwargs):
    """Return the inherent dimensionality of a geometry.

    The inherent dimension is 0 for points, 1 for linestrings and linearrings,
    and 2 for polygons. For geometrycollections it is the max of the containing
    elements. Empty collections and None values return -1.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the dimensionality of.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    Examples
    --------
    >>> import shapely
    >>> from shapely import GeometryCollection, Point, Polygon
    >>> point = Point(0, 0)
    >>> shapely.get_dimensions(point)
    0
    >>> polygon = Polygon([(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)])
    >>> shapely.get_dimensions(polygon)
    2
    >>> shapely.get_dimensions(GeometryCollection([point, polygon]))
    2
    >>> shapely.get_dimensions(GeometryCollection([]))
    -1
    >>> shapely.get_dimensions(None)
    -1

    """
    return lib.get_dimensions(geometry, **kwargs)


def get_coordinate_dimension(geometry, **kwargs):
    """Return the dimensionality of the coordinates in a geometry (2, 3 or 4).

    The return value can be one of the following:

    * Return 2 for geometries with XY coordinate types,
    * Return 3 for XYZ or XYM coordinate types
      (distinguished by :meth:`has_z` or :meth:`has_m`),
    * Return 4 for XYZM coordinate types,
    * Return -1 for missing geometries (``None`` values).

    Note that with GEOS < 3.12, if the first Z coordinate equals ``nan``, this function
    will return ``2``. Geometries with M coordinates are supported with GEOS >= 3.12.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the coordinate dimension of.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    Examples
    --------
    >>> import shapely
    >>> from shapely import Point
    >>> shapely.get_coordinate_dimension(Point(0, 0))
    2
    >>> shapely.get_coordinate_dimension(Point(0, 0, 1))
    3
    >>> shapely.get_coordinate_dimension(None)
    -1

    """
    return lib.get_coordinate_dimension(geometry, **kwargs)


def get_num_coordinates(geometry, **kwargs):
    """Return the total number of coordinates in a geometry.

    Returns 0 for not-a-geometry values.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the number of coordinates of.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    Examples
    --------
    >>> import shapely
    >>> from shapely import GeometryCollection, LineString, Point
    >>> point = Point(0, 0)
    >>> shapely.get_num_coordinates(point)
    1
    >>> shapely.get_num_coordinates(Point(0, 0, 0))
    1
    >>> line = LineString([(0, 0), (1, 1)])
    >>> shapely.get_num_coordinates(line)
    2
    >>> shapely.get_num_coordinates(GeometryCollection([point, line]))
    3
    >>> shapely.get_num_coordinates(None)
    0

    """
    return lib.get_num_coordinates(geometry, **kwargs)


def get_srid(geometry, **kwargs):
    """Return the SRID of a geometry.

    Returns -1 for not-a-geometry values.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the SRID of.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    set_srid

    Examples
    --------
    >>> import shapely
    >>> from shapely import Point
    >>> point = Point(0, 0)
    >>> shapely.get_srid(point)
    0
    >>> with_srid = shapely.set_srid(point, 4326)
    >>> shapely.get_srid(with_srid)
    4326

    """
    return lib.get_srid(geometry, **kwargs)


def set_srid(geometry, srid, **kwargs):
    """Return a geometry with its SRID set.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to set the SRID of.
    srid : int
        The SRID to set on the geometry.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    get_srid

    Examples
    --------
    >>> import shapely
    >>> from shapely import Point
    >>> point = Point(0, 0)
    >>> shapely.get_srid(point)
    0
    >>> with_srid = shapely.set_srid(point, 4326)
    >>> shapely.get_srid(with_srid)
    4326

    """
    return lib.set_srid(geometry, np.intc(srid), **kwargs)


# points


def get_x(point, **kwargs):
    """Return the x-coordinate of a point.

    Parameters
    ----------
    point : Geometry or array_like
        Non-point geometries will result in NaN being returned.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    get_y, get_z, get_m

    Examples
    --------
    >>> import shapely
    >>> from shapely import MultiPoint, Point
    >>> shapely.get_x(Point(1, 2))
    1.0
    >>> shapely.get_x(MultiPoint([(1, 1), (1, 2)]))
    nan

    """
    return lib.get_x(point, **kwargs)


def get_y(point, **kwargs):
    """Return the y-coordinate of a point.

    Parameters
    ----------
    point : Geometry or array_like
        Non-point geometries will result in NaN being returned.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    get_x, get_z, get_m

    Examples
    --------
    >>> import shapely
    >>> from shapely import MultiPoint, Point
    >>> shapely.get_y(Point(1, 2))
    2.0
    >>> shapely.get_y(MultiPoint([(1, 1), (1, 2)]))
    nan

    """
    return lib.get_y(point, **kwargs)


def get_z(point, **kwargs):
    """Return the z-coordinate of a point.

    Parameters
    ----------
    point : Geometry or array_like
        Non-point geometries or geometries without Z dimension will result
        in NaN being returned.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    get_x, get_y, get_m

    Examples
    --------
    >>> import shapely
    >>> from shapely import MultiPoint, Point
    >>> shapely.get_z(Point(1, 2, 3))
    3.0
    >>> shapely.get_z(Point(1, 2))
    nan
    >>> shapely.get_z(MultiPoint([(1, 1, 1), (2, 2, 2)]))
    nan

    """
    return lib.get_z(point, **kwargs)


@requires_geos("3.12.0")
def get_m(point, **kwargs):
    """Return the m-coordinate of a point.

    .. versionadded:: 2.1.0

    Parameters
    ----------
    point : Geometry or array_like
        Non-point geometries or geometries without M dimension will result
        in NaN being returned.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    get_x, get_y, get_z

    Examples
    --------
    >>> import shapely
    >>> from shapely import Point, from_wkt
    >>> shapely.get_m(from_wkt("POINT ZM (1 2 3 4)"))
    4.0
    >>> shapely.get_m(from_wkt("POINT M (1 2 4)"))
    4.0
    >>> shapely.get_m(Point(1, 2, 3))
    nan
    >>> shapely.get_m(from_wkt("MULTIPOINT M ((1 1 1), (2 2 2))"))
    nan

    """
    return lib.get_m(point, **kwargs)


# linestrings


def get_point(geometry, index, **kwargs):
    """Return the nth point of a linestring or linearring.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the point of.
    index : int or array_like
        Negative values count from the end of the linestring backwards.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    get_num_points

    Examples
    --------
    >>> import shapely
    >>> from shapely import LinearRing, LineString, MultiPoint, Point
    >>> line = LineString([(0, 0), (1, 1), (2, 2), (3, 3)])
    >>> shapely.get_point(line, 1)
    <POINT (1 1)>
    >>> shapely.get_point(line, -2)
    <POINT (2 2)>
    >>> shapely.get_point(line, [0, 3]).tolist()
    [<POINT (0 0)>, <POINT (3 3)>]

    The function works the same for LinearRing input:

    >>> shapely.get_point(LinearRing([(0, 0), (1, 1), (2, 2), (0, 0)]), 1)
    <POINT (1 1)>

    For non-linear geometries it returns None:

    >>> shapely.get_point(MultiPoint([(0, 0), (1, 1), (2, 2), (3, 3)]), 1) is None
    True
    >>> shapely.get_point(Point(1, 1), 0) is None
    True

    """
    return lib.get_point(geometry, np.intc(index), **kwargs)


def get_num_points(geometry, **kwargs):
    """Return the number of points in a linestring or linearring.

    Returns 0 for not-a-geometry values. The number of points in geometries
    other than linestring or linearring equals zero.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the number of points of.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    get_point
    get_num_geometries

    Examples
    --------
    >>> import shapely
    >>> from shapely import LineString, MultiPoint
    >>> shapely.get_num_points(LineString([(0, 0), (1, 1), (2, 2), (3, 3)]))
    4
    >>> shapely.get_num_points(MultiPoint([(0, 0), (1, 1), (2, 2), (3, 3)]))
    0
    >>> shapely.get_num_points(None)
    0

    """
    return lib.get_num_points(geometry, **kwargs)


# polygons


def get_exterior_ring(geometry, **kwargs):
    """Return the exterior ring of a polygon.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the exterior ring of.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    get_interior_ring

    Examples
    --------
    >>> import shapely
    >>> from shapely import Point, Polygon
    >>> shapely.get_exterior_ring(Polygon([(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)]))
    <LINEARRING (0 0, 0 10, 10 10, 10 0, 0 0)>
    >>> shapely.get_exterior_ring(Point(1, 1)) is None
    True

    """
    return lib.get_exterior_ring(geometry, **kwargs)


def get_interior_ring(geometry, index, **kwargs):
    """Return the nth interior ring of a polygon.

    The number of interior rings in non-polygons equals zero.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the interior ring of.
    index : int or array_like
        Negative values count from the end of the interior rings backwards.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    get_exterior_ring
    get_num_interior_rings

    Examples
    --------
    >>> import shapely
    >>> from shapely import Point, Polygon
    >>> polygon_with_hole = Polygon(
    ...     [(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)],
    ...     holes=[[(2, 2), (2, 4), (4, 4), (4, 2), (2, 2)]]
    ... )
    >>> shapely.get_interior_ring(polygon_with_hole, 0)
    <LINEARRING (2 2, 2 4, 4 4, 4 2, 2 2)>
    >>> shapely.get_interior_ring(polygon_with_hole, 1) is None
    True
    >>> polygon = Polygon([(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)])
    >>> shapely.get_interior_ring(polygon, 0) is None
    True
    >>> shapely.get_interior_ring(Point(0, 0), 0) is None
    True

    """
    return lib.get_interior_ring(geometry, np.intc(index), **kwargs)


def get_num_interior_rings(geometry, **kwargs):
    """Return number of internal rings in a polygon.

    Returns 0 for not-a-geometry values.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the number of interior rings of.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    get_exterior_ring
    get_interior_ring

    Examples
    --------
    >>> import shapely
    >>> from shapely import Point, Polygon
    >>> polygon = Polygon([(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)])
    >>> shapely.get_num_interior_rings(polygon)
    0
    >>> polygon_with_hole = Polygon(
    ...     [(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)],
    ...     holes=[[(2, 2), (2, 4), (4, 4), (4, 2), (2, 2)]]
    ... )
    >>> shapely.get_num_interior_rings(polygon_with_hole)
    1
    >>> shapely.get_num_interior_rings(Point(0, 0))
    0
    >>> shapely.get_num_interior_rings(None)
    0

    """
    return lib.get_num_interior_rings(geometry, **kwargs)


# collections

# Policy for handling invalid geometries that can be created when merging polygons
# into a MultiPolygon (touching/overlapping rings make a MultiPolygon invalid).
OnInvalidType = Literal[
    "raise",
    "warn",
    "keep",
    "geometrycollection",
    "make_valid_linework",
    "make_valid_structure",
]


def collection_extract(
    geometry,
    base_geometrytype: int | ArrayLike,
    on_invalid: OnInvalidType = "geometrycollection",
) -> BaseGeometry | NDArray[np.object_] | None:
    """Extract the parts from the input that comply with the type specified.

    If multiple polygons are extracted and they are adjacent or overlapping, the
    resulting MultiPolygon would be invalid. The `on_invalid` parameter
    determines what is returned in that case. Empty multipart geometries of a
    kept type are returned as-is.

    .. versionadded:: 2.3.0

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to extract parts from.
    base_geometrytype : int or array_like
        The type of geometries to keep in the output. Either one or an
        array_like of BaseGeometryType or an int with one of the following
        values: 0: all, 1: points, 2: lines, 3: polygons.
    on_invalid : {'raise', 'warn', 'keep', 'geometrycollection', \
            'make_valid_linework', 'make_valid_structure'}, \
            default 'geometrycollection'
        How to handle invalid geometries that can be created when merging
        polygons into a MultiPolygon (touching/overlapping rings make a
        MultiPolygon invalid). Only used when ``base_geometrytype=3``
        (polygons); ignored for other types. One of:

        - 'raise': Raise ValueError.
        - 'warn': Issue warning and return invalid geometry.
        - 'keep': Return invalid geometry as-is.
        - 'geometrycollection': Return GeometryCollection of the parts (the
          default).
        - 'make_valid_linework': Apply shapely.make_valid with
          method='linework'.
        - 'make_valid_structure': Apply shapely.make_valid with
          method='structure'.

    Returns
    -------
    Geometry or ndarray
        Geometry or array of geometries containing only parts of the base
        geometry type specified. If no parts of the requested type are found,
        an empty geometry of the requested type is returned: an empty atomic
        geometry for atomic input, an empty multitype for multi-type or
        collection input. For None input geometries, the result is also None.

    Raises
    ------
    ValueError
        If geometry is an unsupported geometry type, base_geometrytype is
        invalid, or on_invalid is 'raise' and an invalid MultiPolygon would be
        created.

    Examples
    --------
    >>> import shapely
    >>> from shapely import GeometryCollection, Point, LineString
    >>> gc = GeometryCollection([Point(0, 0), LineString([(0, 0), (1, 1)])])
    >>> shapely.collection_extract(gc, base_geometrytype=1)
    <POINT (0 0)>
    """
    if geometry is None:
        return None
    geometry = _extract_0dim_ndarray(geometry)

    def to_base_geometrytype_id(base_type) -> int:
        if isinstance(base_type, int | np.integer):
            if base_type not in [0, 1, 2, 3]:
                raise ValueError(f"Invalid value for base_geometrytype: {base_type}")
        elif base_type is None:
            raise ValueError("Invalid value for base_geometrytype: None")
        else:
            raise ValueError(f"Invalid type for base_geometrytype: {type(base_type)}")

        return base_type

    # Single geometry.
    if not _is_arraylike(geometry):
        if _is_arraylike(base_geometrytype):
            raise ValueError(
                "single geometry passed, but base_geometrytype is arraylike"
            )

        base_geometrytype_id = to_base_geometrytype_id(base_geometrytype)
        # _collection_extract_single only returns None for None input, which is
        # already handled above. On no-match it returns an empty geometry of the
        # asked type: atomic for atomic input, multitype for multi/collection
        # input.
        return _collection_extract_single(
            geometry=geometry,
            base_geometrytype_id=base_geometrytype_id,
            on_invalid=on_invalid,
        )

    # Geometry is arraylike.
    if not _is_arraylike(base_geometrytype):
        # One base_geometrytype for all geometries.
        base_geometrytype_id = to_base_geometrytype_id(base_geometrytype)

        # Lazy import to avoid circular dependency at module load time.
        from shapely.predicates import is_missing

        # If all geometry needs to be kept, just return the input
        if base_geometrytype_id == 0:
            return geometry

        # Note: np.array already copies, so the input is not mutated below.
        result = np.array(geometry)
        input_types = get_type_id(result)
        # Remember which rows were None in the input: they stay None in the output.
        # Note: get_type_id returns -1 for None.
        input_is_none = input_types == -1

        # Extract the rows that are GeometryCollections
        is_collection = input_types == 7
        result[is_collection] = np.array(
            [
                _collection_extract_single(
                    geometry=geom,
                    base_geometrytype_id=base_geometrytype_id,
                    on_invalid=on_invalid,
                )
                for geom in result[is_collection]
            ]
        )

        # Rows without a result: None inputs stay None, other rows get an empty
        # geometry of the requested type: an empty atomic geometry for atomic
        # input, an empty multitype for multi-type or collection input.
        # Non-collection rows of a wrong type were never extracted, so they have
        # no result. Collection rows were extracted above and already got their
        # result or empty geometry from _collection_extract_single; only a None
        # extraction result counts as "no result" for them.
        no_result = ~_kept_types_mask(input_types, base_geometrytype_id)
        no_result[is_collection] = is_missing(result[is_collection])
        no_result &= ~input_is_none
        if no_result.any():
            # Type ids 4-7 are the multi-type geometries and geometrycollections.
            is_multi_input = (input_types >= 4) & (input_types <= 7)
            result[no_result & ~is_multi_input] = BaseGeometryType(
                base_geometrytype_id
            ).to_singletype()
            result[no_result & is_multi_input] = BaseGeometryType(
                base_geometrytype_id
            ).to_multitype()

    else:
        # Arraylike base_geometrytype: extract the base_geometrytype specified for each
        # geometry individually.
        assert isinstance(base_geometrytype, Iterable)
        base_geometrytype_ids = [
            to_base_geometrytype_id(base_type) for base_type in base_geometrytype
        ]
        if len(base_geometrytype_ids) != len(geometry):
            raise ValueError(
                "geometry and base_geometrytype are arraylike, so len must be equal"
            )

        # Every row is extracted individually, so each row gets its own empty
        # geometry of the asked type on no-match (atomic for atomic input,
        # multitype for multi/collection input); None inputs stay None.
        result = np.array(
            [
                _collection_extract_single(
                    geometry=geom, base_geometrytype_id=base_id, on_invalid=on_invalid
                )
                for geom, base_id in zip(geometry, base_geometrytype_ids, strict=True)
            ]
        )

    return result


def _collection_extract_single(
    geometry: BaseGeometry | None,
    base_geometrytype_id: int,
    on_invalid: OnInvalidType = "geometrycollection",
) -> BaseGeometry | None:
    """Extract the requested base type from a collection for a single geometry."""
    if geometry is None:
        return None
    if base_geometrytype_id == 0:
        return geometry
    if isinstance(geometry, np.ndarray) and np.ndim(geometry) == 0:
        # geometry is a single-element ndarray: this is not supported
        raise ValueError(
            "input geometry is a 1-element ndarray, extract it using geometry.item()"
        )

    if isinstance(geometry, MultiPoint | Point):
        if base_geometrytype_id == 1:
            return geometry
    elif isinstance(geometry, LineString | MultiLineString):
        if base_geometrytype_id == 2:
            return geometry
    elif isinstance(geometry, MultiPolygon | Polygon):
        if base_geometrytype_id == 3:
            return geometry
    elif isinstance(geometry, GeometryCollection):
        # Extract the parts of the requested type: direct parts first, then the
        # results extracted from nested geometrycollections. The type dispatch is
        # hoisted out of the per-part recursion: only nested GeometryCollections
        # are recursed into, direct parts are filtered with isinstance checks
        # against the kept types.
        direct = []
        nested = []
        keep_types = BaseGeometryType(base_geometrytype_id).geometrytypes
        for geom in geometry.geoms:
            if isinstance(geom, keep_types):
                direct.append(geom)
            elif isinstance(geom, GeometryCollection):
                extracted = _collection_extract_single(
                    geom,
                    base_geometrytype_id=base_geometrytype_id,
                    on_invalid=on_invalid,
                )
                if extracted is not None:
                    nested.append(extracted)
            elif not isinstance(geom, BaseGeometry):
                # Known geometry types of a non-kept base_geometrytype are skipped,
                # like the recursive dispatch does; only non-geometry objects raise.
                # Unreachable: GeometryCollection can only contain BaseGeometry objects
                raise ValueError(  # pragma: no cover
                    f"Invalid/unsupported geometry(type): {geom}"
                )
        results = direct + nested

        if len(results) == 0:
            # No matching parts: collection input gives an empty multitype of the
            # asked type.
            return BaseGeometryType(base_geometrytype_id).to_multitype()
        elif len(results) == 1:
            return results[0]

        # Flatten multipart results so they can be merged into a single multigeometry.
        # Note: deep nested GeometryCollections are flattened by the recursion above.
        if any(isinstance(g, BaseMultipartGeometry) for g in results):
            flattened = []
            for g in results:
                if isinstance(g, BaseMultipartGeometry):
                    flattened.extend(g.geoms)
                else:
                    flattened.append(g)
            results = flattened

        # Merge into a single multigeometry.
        # Lazy import to avoid circular dependency at module load time.
        from shapely.creation import multilinestrings, multipoints, multipolygons

        results = np.array(results, dtype=object)
        if base_geometrytype_id == 1:
            result = multipoints(results)
        elif base_geometrytype_id == 2:
            result = multilinestrings(results)
        else:  # base_geometrytype_id == 3
            result = multipolygons(results)
            # A multipolygon with touching rings is not valid, so the on_invalid
            # policy determines what is returned in that case.
            assert isinstance(result, MultiPolygon)
            result = _validate_multipolygon(result, results.tolist(), on_invalid)

        assert isinstance(result, BaseGeometry)
        return result
    else:
        # Unreachable: all shapely geometry types are handled by the isinstance
        # checks above (Point, MultiPoint, LineString, MultiLineString, Polygon,
        # MultiPolygon, GeometryCollection)
        raise ValueError(  # pragma: no cover
            f"Invalid/unsupported geometry(type): {geometry}"
        )

    # No parts of the asked base_geometrytype were found: return an empty
    # geometry of the asked type. For atomic input an empty atomic geometry,
    # for multi-type or collection input an empty multitype.
    if isinstance(geometry, BaseMultipartGeometry):
        return BaseGeometryType(base_geometrytype_id).to_multitype()

    return BaseGeometryType(base_geometrytype_id).to_singletype()


def _extract_0dim_ndarray(geometry: Any) -> Any:
    """Extract the geometry from a 0-dimensional ndarray, if applicable."""
    # If the geometry is a 0 dimension ndarray, return it as simple geometry
    if isinstance(geometry, np.ndarray) and np.ndim(geometry) == 0:
        return geometry.item()

    return geometry


def _is_arraylike(a: Any) -> bool:
    """Check if the input is array-like (list, tuple, ndarray, etc.).

    Excludes strings, dicts, sets, and other non-sequence types that have
    ``__len__`` but are not valid geometry collections.
    """
    if isinstance(a, (str, bytes, dict, set)):
        return False
    return isinstance(a, (list, tuple, np.ndarray)) or (
        hasattr(a, "__len__") and hasattr(a, "__getitem__")
    )


def _kept_types_mask(
    types: NDArray[np.integer], base_geometrytype_id: int
) -> NDArray[np.bool_]:
    """Return a boolean mask of the `types` values kept by the base_geometrytype.

    Parameters
    ----------
    types : ndarray of int
        Array of GEOS geometry type IDs.
    base_geometrytype_id : int
        The base geometry type ID to filter by.

    Returns
    -------
    ndarray of bool
        Boolean mask indicating which types are kept.

    Notes
    -----
    Fast alternative to np.isin, which has a large fixed overhead, especially
    for small arrays. For small arrays a Python-level loop with set membership
    is fastest, as it avoids the fixed dispatch overhead of several numpy
    operations; for larger arrays the vectorized loop below wins.
    """
    type_ids = BaseGeometryType(base_geometrytype_id).geometrytype_ids
    if types.size <= 32:
        id_set = set(type_ids)
        return np.array([t in id_set for t in types.tolist()], dtype=bool)
    mask = np.zeros_like(types, dtype=bool)
    for type_id in type_ids:
        mask |= types == type_id
    return mask


def _validate_multipolygon(
    result: MultiPolygon,
    parts: list[BaseGeometry],
    on_invalid: OnInvalidType,
) -> BaseGeometry:
    """Validate the polygon result and apply the on_invalid policy.

    Parameters
    ----------
    result : MultiPolygon
        The MultiPolygon that was created, possibly invalid.
    parts : list of BaseGeometry
        The original polygon parts that were merged into the MultiPolygon.
    on_invalid : {'raise', 'warn', 'keep', 'geometrycollection', \
            'make_valid_linework', 'make_valid_structure'}
        The policy to apply when the MultiPolygon is invalid:

        - 'raise': Raise a ValueError.
        - 'warn': Issue a warning and return the invalid MultiPolygon.
        - 'keep': Return the invalid MultiPolygon as-is.
        - 'geometrycollection': Return a GeometryCollection of the parts.
        - 'make_valid_linework': Apply shapely.make_valid with
          method='linework'.
        - 'make_valid_structure': Apply shapely.make_valid with
          method='structure'.

    Returns
    -------
    BaseGeometry
        The result geometry according to the on_invalid policy. If the
        MultiPolygon is valid, it is returned as-is regardless of the policy
        (except for 'keep', which skips the validity check entirely).

    Raises
    ------
    ValueError
        If on_invalid is 'raise' and the MultiPolygon is invalid, or if
        on_invalid has an unknown value.
    """
    # Lazy import to avoid circular dependency at module load time.
    from shapely.constructive import make_valid

    # "keep" returns as-is without the expensive is_valid check.
    if on_invalid == "keep":
        return result

    if result.is_valid:
        return result

    if on_invalid == "geometrycollection":
        return GeometryCollection(parts)
    elif on_invalid == "make_valid_linework":
        validated = make_valid(result, method="linework")
        # Linework can return collapsed lower-dimensional parts (lines, points)
        # alongside the polygons, so extract only polygons.
        # on_invalid="keep" is used because make_valid output is already valid.
        extracted = _collection_extract_single(
            validated, base_geometrytype_id=3, on_invalid="keep"
        )
        assert isinstance(extracted, BaseGeometry)
        return extracted
    elif on_invalid == "make_valid_structure":
        return make_valid(result, method="structure", keep_collapsed=False)
    elif on_invalid == "warn":
        warnings.warn(
            "Invalid MultiPolygon created (touching/overlapping rings), "
            "returning as-is. Use on_invalid to control this behaviour.",
            stacklevel=3,
        )
        return result
    elif on_invalid == "raise":
        raise ValueError(
            "Invalid MultiPolygon would be created (touching/overlapping rings). "
            "Use on_invalid to control this behaviour."
        )
    else:
        raise ValueError(f"Invalid value for on_invalid: {on_invalid}")


def get_geometry(geometry, index, **kwargs):
    """Return the nth geometry from a collection of geometries.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the nth geometry of.
    index : int or array_like
        Negative values count from the end of the collection backwards.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    Notes
    -----
    - simple geometries act as length-1 collections
    - out-of-range values return None

    See Also
    --------
    get_num_geometries, get_parts

    Examples
    --------
    >>> import shapely
    >>> from shapely import Point, MultiPoint , GeometryCollection
    >>> multipoint = MultiPoint([(0, 0), (1, 1), (2, 2), (3, 3)])
    >>> shapely.get_geometry(multipoint, 1)
    <POINT (1 1)>
    >>> shapely.get_geometry(multipoint, -1)
    <POINT (3 3)>
    >>> shapely.get_geometry(multipoint, 5) is None
    True
    >>> shapely.get_geometry(Point(1, 1), 0)
    <POINT (1 1)>
    >>> shapely.get_geometry(Point(1, 1), 1) is None
    True

    """
    return lib.get_geometry(geometry, np.intc(index), **kwargs)


# Note: future plan is to change this signature over a few releases:
# shapely 2.0:
#   get_parts(geometry, return_index=False)
# shapely 2.1: shows deprecation warning about positional 'return_index'
# shapely 2.3: change category of warning to FutureWarning
#   get_parts(geometry, return_index=False, *, recursive=False):
# shapely 2.4: enforce keyword-only arguments before 'return_index'
#   get_parts(geometry, *, return_index=False, recursive=False)


@deprecate_positional(["return_index"], category=FutureWarning)
def get_parts(geometry, return_index=False, *, recursive=False):
    """Get parts of each GeometryCollection or Multi* geometry object.

    A copy of each geometry in the GeometryCollection or Multi* geometry object
    is returned.

    Note: By default, only direct parts are extracted, so nested geometries
    may require multiple calls. With recursive=True, parts of nested
    GeometryCollections and multipart geometries are extracted in a single call.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the parts of.
    return_index : bool, default False
        If True, will return a tuple of ndarrays of (parts, indexes), where
        indexes are the indexes of the original geometries in the source array.

        .. deprecated:: 2.1.0
            A deprecation warning is shown if ``return_index`` is specified as
            a positional argument. This will need to be specified as a keyword
            argument in a future release.
    recursive : bool, default False
        If False, only the top-level parts are extracted.
        If True, nested GeometryCollections and multipart geometries
        are also extracted recursively.

    Returns
    -------
    ndarray of parts or tuple of (parts, indexes)

    See Also
    --------
    get_geometry, get_rings

    Examples
    --------
    >>> import shapely
    >>> from shapely import GeometryCollection, MultiPoint, Point
    >>> shapely.get_parts(MultiPoint([(0, 1), (2, 3)])).tolist()
    [<POINT (0 1)>, <POINT (2 3)>]
    >>> parts, index = shapely.get_parts([MultiPoint([(0, 1)]), \
MultiPoint([(4, 5), (6, 7)])], return_index=True)
    >>> parts.tolist()
    [<POINT (0 1)>, <POINT (4 5)>, <POINT (6 7)>]
    >>> index.tolist()
    [0, 1, 1]
    >>> gc = GeometryCollection([MultiPoint([(0, 1), (2, 3)]), Point(2, 2)])
    >>> shapely.get_parts(gc).tolist()
    [<MULTIPOINT ((0 1), (2 3))>, <POINT (2 2)>]
    >>> parts, indexes = shapely.get_parts(gc, recursive=True, return_index=True)
    >>> parts.tolist()
    [<POINT (0 1)>, <POINT (2 3)>, <POINT (2 2)>]
    >>> indexes.tolist()
    [0, 0, 0]

    """
    geometry = np.asarray(geometry, dtype=np.object_)
    geometry = np.atleast_1d(geometry)

    if geometry.ndim != 1:
        raise ValueError("Array should be one dimensional")
    parts, index = _geometry_helpers.get_parts(geometry)
    if recursive:
        final_parts = []
        final_indexes = []
        for part, original_index in zip(parts, index, strict=True):
            if isinstance(part, BaseMultipartGeometry):
                subparts = get_parts(part, recursive=True)
                final_parts.extend(subparts)
                final_indexes.extend([original_index] * len(subparts))
            else:
                final_parts.append(part)
                final_indexes.append(original_index)

        parts = np.asarray(final_parts, dtype=np.object_)
        index = np.asarray(final_indexes, dtype=np.intp)

    if return_index:
        return parts, index
    else:
        return parts


# Note: future plan is to change this signature over a few releases:
# shapely 2.0:
#   get_rings(geometry, return_index=False)
# shapely 2.1: shows deprecation warning about positional 'return_index'
# shapely 2.3: change category of warning to FutureWarning
# shapely 2.4: enforce keyword-only arguments before 'return_index'
#   get_rings(geometry, *, return_index=False)


@deprecate_positional(["return_index"], category=FutureWarning)
def get_rings(geometry, return_index=False):
    """Get rings of Polygon geometry object.

    For each Polygon, the first returned ring is always the exterior ring
    and potential subsequent rings are interior rings.

    If the geometry is not a Polygon, nothing is returned (empty array for
    scalar geometry input or no element in output array for array input).

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the rings of.
    return_index : bool, default False
        If True, will return a tuple of ndarrays of (rings, indexes), where
        indexes are the indexes of the original geometries in the source array.

        .. deprecated:: 2.1.0
            A deprecation warning is shown if ``return_index`` is specified as
            a positional argument. This will need to be specified as a keyword
            argument in a future release.

    Returns
    -------
    ndarray of rings or tuple of (rings, indexes)

    See Also
    --------
    get_exterior_ring, get_interior_ring, get_parts

    Examples
    --------
    >>> import shapely
    >>> from shapely import Polygon
    >>> polygon_with_hole = Polygon(
    ...     [(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)],
    ...     holes=[[(2, 2), (2, 4), (4, 4), (4, 2), (2, 2)]]
    ... )
    >>> shapely.get_rings(polygon_with_hole).tolist()
    [<LINEARRING (0 0, 0 10, 10 10, 10 0, 0 0)>,
     <LINEARRING (2 2, 2 4, 4 4, 4 2, 2 2)>]

    With ``return_index=True``:

    >>> polygon = Polygon([(0, 0), (2, 0), (2, 2), (0, 2), (0, 0)])
    >>> rings, index = shapely.get_rings(
    ...     [polygon, polygon_with_hole],
    ...     return_index=True
    ... )
    >>> rings.tolist()
    [<LINEARRING (0 0, 2 0, 2 2, 0 2, 0 0)>,
     <LINEARRING (0 0, 0 10, 10 10, 10 0, 0 0)>,
     <LINEARRING (2 2, 2 4, 4 4, 4 2, 2 2)>]
    >>> index.tolist()
    [0, 1, 1]

    """
    geometry = np.asarray(geometry, dtype=np.object_)
    geometry = np.atleast_1d(geometry)

    if geometry.ndim != 1:
        raise ValueError("Array should be one dimensional")

    if return_index:
        return _geometry_helpers.get_parts(geometry, extract_rings=True)

    return _geometry_helpers.get_parts(geometry, extract_rings=True)[0]


def get_num_geometries(geometry, **kwargs):
    """Return number of geometries in a collection.

    Returns 0 for not-a-geometry values. The number of geometries in points,
    linestrings, linearrings and polygons equals one.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the number of geometries of.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    get_num_points
    get_geometry

    Examples
    --------
    >>> import shapely
    >>> from shapely import MultiPoint, Point
    >>> shapely.get_num_geometries(MultiPoint([(0, 0), (1, 1), (2, 2), (3, 3)]))
    4
    >>> shapely.get_num_geometries(Point(1, 1))
    1
    >>> shapely.get_num_geometries(None)
    0

    """
    return lib.get_num_geometries(geometry, **kwargs)


def get_precision(geometry, **kwargs):
    """Get the precision of a geometry.

    If a precision has not been previously set, it will be 0 (double
    precision). Otherwise, it will return the precision grid size that was
    set on a geometry.

    Returns NaN for not-a-geometry values.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to get the precision of.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    set_precision

    Examples
    --------
    >>> import shapely
    >>> from shapely import Point
    >>> point = Point(1, 1)
    >>> shapely.get_precision(point)
    0.0
    >>> geometry = shapely.set_precision(point, 1.0)
    >>> shapely.get_precision(geometry)
    1.0
    >>> shapely.get_precision(None)
    nan

    """
    return lib.get_precision(geometry, **kwargs)


class SetPrecisionMode(ParamEnum):
    valid_output = 0
    pointwise = 1
    keep_collapsed = 2


def set_precision(geometry, grid_size, mode="valid_output", **kwargs):
    """Return geometry with the precision set to a precision grid size.

    By default, geometries use double precision coordinates (grid_size = 0).

    Coordinates will be rounded if the precision grid specified is less precise
    than the input geometry. Duplicated vertices will be dropped from lines and
    polygons for grid sizes greater than 0. Line and polygon geometries may
    collapse to empty geometries if all vertices are closer together than
    ``grid_size`` or if a polygon becomes significantly narrower than
    ``grid_size``. Spikes or sections in polygons narrower than ``grid_size``
    after rounding the vertices will be removed, which can lead to multipolygons
    or empty geometries. Z values, if present, will not be modified.

    Notes
    -----
    * subsequent operations will always be performed in the precision of the
      geometry with higher precision (smaller "grid_size"). That same precision
      will be attached to the operation outputs.
    * input geometries should be geometrically valid; unexpected results may
      occur if input geometries are not.
    * the geometry returned will be in
      :ref:`mild canonical form <canonical-form>`, and the order of vertices can
      change and should not be relied upon.
    * returns None if geometry is None.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to set the precision of.
    grid_size : float
        Precision grid size. If 0, will use double precision (will not modify
        geometry if precision grid size was not previously set). If this
        value is more precise than input geometry, the input geometry will
        not be modified.
    mode : {'valid_output', 'pointwise', 'keep_collapsed'}, default 'valid_output'
        This parameter determines the way a precision reduction is applied on
        the geometry. There are three modes:

        1. `'valid_output'` (default):  The output is always valid. Collapsed
           geometry elements (including both polygons and lines) are removed.
           Duplicate vertices are removed.
        2. `'pointwise'`: Precision reduction is performed pointwise. Output
           geometry may be invalid due to collapse or self-intersection.
           Duplicate vertices are not removed. In GEOS this option is called
           NO_TOPO.
        3. `'keep_collapsed'`: Like the default mode, except that collapsed
           linear geometry elements are preserved. Collapsed polygonal input
           elements are removed. Duplicate vertices are removed.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    See Also
    --------
    get_precision

    Examples
    --------
    >>> import shapely
    >>> from shapely import LineString, Point
    >>> shapely.set_precision(Point(0.9, 0.9), 1.0)
    <POINT (1 1)>
    >>> shapely.set_precision(Point(0.9, 0.9, 0.9), 1.0)
    <POINT Z (1 1 0.9)>
    >>> shapely.set_precision(LineString([(0, 0), (0, 0.1), (0, 1), (1, 1)]), 1.0)
    <LINESTRING (0 0, 0 1, 1 1)>
    >>> shapely.set_precision(LineString([(0, 0), (0, 0.1), (0.1, 0.1)]), 1.0, mode="valid_output")
    <LINESTRING EMPTY>
    >>> shapely.set_precision(LineString([(0, 0), (0, 0.1), (0.1, 0.1)]), 1.0, mode="pointwise")
    <LINESTRING (0 0, 0 0, 0 0)>
    >>> shapely.set_precision(LineString([(0, 0), (0, 0.1), (0.1, 0.1)]), 1.0, mode="keep_collapsed")
    <LINESTRING (0 0, 0 0)>
    >>> shapely.set_precision(None, 1.0) is None
    True

    """  # noqa: E501
    if isinstance(mode, str):
        mode = SetPrecisionMode.get_value(mode)
    elif not np.isscalar(mode):
        raise TypeError("mode only accepts scalar values")
    elif mode not in SetPrecisionMode.values:
        raise ValueError("set_precision function called with illegal mode")
    return lib.set_precision(geometry, grid_size, np.intc(mode), **kwargs)


def force_2d(geometry, **kwargs):
    """Force the dimensionality of a geometry to 2D.

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to force to 2D.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    Examples
    --------
    >>> import shapely
    >>> from shapely import LineString, Point, Polygon, from_wkt
    >>> shapely.force_2d(Point(0, 0, 1))
    <POINT (0 0)>
    >>> shapely.force_2d(Point(0, 0))
    <POINT (0 0)>
    >>> shapely.force_2d(LineString([(0, 0, 0), (0, 1, 1), (1, 1, 2)]))
    <LINESTRING (0 0, 0 1, 1 1)>
    >>> shapely.force_2d(from_wkt("POLYGON Z EMPTY"))
    <POLYGON EMPTY>
    >>> shapely.force_2d(None) is None
    True

    """
    return lib.force_2d(geometry, **kwargs)


def force_3d(geometry, z=0.0, **kwargs):
    """Force the dimensionality of a geometry to 3D.

    2D geometries will get the provided Z coordinate; Z coordinates of 3D geometries
    are unchanged (unless they are nan).

    Note that for empty geometries, 3D is only supported for simple geometries
    (non-collections).

    Parameters
    ----------
    geometry : Geometry or array_like
        Geometry or geometries to force to 3D.
    z : float or array_like, default 0.0
        The Z coordinate value to set on the geometry.
    **kwargs
        See :ref:`NumPy ufunc docs <ufuncs.kwargs>` for other keyword arguments.

    Examples
    --------
    >>> import shapely
    >>> from shapely import LineString, Point
    >>> shapely.force_3d(Point(0, 0), z=3)
    <POINT Z (0 0 3)>
    >>> shapely.force_3d(Point(0, 0, 0), z=3)
    <POINT Z (0 0 0)>
    >>> shapely.force_3d(LineString([(0, 0), (0, 1), (1, 1)]))
    <LINESTRING Z (0 0 0, 0 1 0, 1 1 0)>
    >>> shapely.force_3d(None) is None
    True

    """
    if np.isnan(z).any():
        raise ValueError("It is not allowed to set the Z coordinate to NaN.")
    return lib.force_3d(geometry, z, **kwargs)


def get_segments(
    geometry,
    *,
    include_z=False,
    return_index=False,
    **kwargs,
):
    """Get segments of each input linear geometry object.

    Here 'segments' is defined as the individual pairwise coordinates
    comprising a LineString or LinearRing. Multi* geometry objects are not supported.

    .. versionadded:: 2.2.0

    Parameters
    ----------
    geometry : Geometry or array_like
        A single linear object or collection of linear objects.
    include_z : bool, default False
        If True, return LINESTRING Z (3D) geometries.
    return_index : bool, default False
        If True, also return the index of each returned geometry as a separate
        ndarray of integers.
    **kwargs : dict
        Keyword arguments to pass into ``shapely.linestrings()``.

    Returns
    -------
    ndarray of constituent pairwise segments.

    See Also
    --------
    get_parts, get_coordinates, linestrings

    Examples
    --------
    >>> from shapely import get_segments
    >>> from shapely import LineString, LinearRing

    Return the 2 constituent pairwise segments of a 3-coordinate linestring.

    >>> get_segments(LineString(([0, 0], [1, 1], [2, 2]))).tolist()
    [<LINESTRING (0 0, 1 1)>, <LINESTRING (1 1, 2 2)>]

    Return the 3 constituent pairwise segments of a 4-coordinate linearring.

    >>> get_segments(LinearRing(([0, 0], [1, 1], [2, 2], [0,0]))).tolist()
    [<LINESTRING (0 0, 1 1)>, <LINESTRING (1 1, 2 2)>, <LINESTRING (2 2, 0 0)>]

    When ``return_index=True``, indexes are returned also:

    >>> segments, index = get_segments(
    ...      [
    ...          LineString(([0, 0], [1, 1], [2, 2])),
    ...          LinearRing(([0, 0], [1, 1], [2, 2], [0,0])),
    ...      ],
    ...      return_index=True,
    ... )
    >>> segments.tolist(), index.tolist()
    ([<LINESTRING (0 0, 1 1)>,
      <LINESTRING (1 1, 2 2)>,
      <LINESTRING (0 0, 1 1)>,
      <LINESTRING (1 1, 2 2)>,
      <LINESTRING (2 2, 0 0)>],
     [0, 0, 1, 1, 1])

    By default the third dimension (Z) is ignored.

    >>> get_segments(LineString(([0, 0, 1], [1, 1, 1], [2, 2, 1]))).tolist()
    [<LINESTRING (0 0, 1 1)>, <LINESTRING (1 1, 2 2)>]
    >>> get_segments(
    ...     LineString(([0, 0, 1], [1, 1, 1], [2, 2, 1])), include_z=True,
    ... ).tolist()
    [<LINESTRING Z (0 0 1, 1 1 1)>, <LINESTRING Z (1 1 1, 2 2 1)>]

    If geometries don't have a Z dimension, these values will be NaN.

    >>> get_segments(LineString(([0, 0], [1, 1], [2, 2])), include_z=True).tolist()
    [<LINESTRING Z (0 0 NaN, 1 1 NaN)>, <LINESTRING Z (1 1 NaN, 2 2 NaN)>]

    """
    geometry = np.asarray(geometry, dtype=np.object_)
    geometry = np.atleast_1d(geometry)
    if geometry.ndim != 1:
        raise ValueError("Array should be one dimensional")

    # Ensure valid geometry type
    allowed_type_values = [
        GeometryType.LINESTRING.value,
        GeometryType.LINEARRING.value,
        GeometryType.MISSING.value,
    ]
    valid_geometries = np.isin(get_type_id(geometry), allowed_type_values)
    if not valid_geometries.all():
        raise ValueError("Geometry type is not supported")

    # Not currently supported for linestrings
    include_m = False
    # Always return index for get_coordinates()
    xys, idx_coords = lib.get_coordinates(geometry, include_z, include_m, True)

    # Create a mask for which coordinates are NOT the last in their group
    # Last coordinate in each group has idx_coords[i] != idx_coords[i+1]
    is_not_last = np.concatenate((idx_coords[:-1] == idx_coords[1:], [False]))

    # Get indices of segment starts (all coords except last in each group)
    segment_starts = np.where(is_not_last)[0]
    segment_ends = segment_starts + 1

    # Stack the segment coordinates: each segment is [start_point, end_point]
    segment_coords = np.stack([xys[segment_starts], xys[segment_ends]], axis=1)

    # 'allow' NaN linestrings
    allow_nan = np.intc(0)
    lines = lib.linestrings(segment_coords, allow_nan, **kwargs)

    # Efficiently compute idx_lines from segment_starts
    if return_index:
        # Return the index location of the original input geometry
        idx_lines = idx_coords[segment_starts]
        return lines, idx_lines
    else:
        return lines
