import warnings
from typing import Any, cast

import numpy as np
import pytest

import shapely
from shapely import (
    LinearRing,
    LineString,
    MultiPolygon,
    Point,
    Polygon,
    collection_extract,
)
from shapely._geometry import BaseGeometryType, _collection_extract_single
from shapely.geometry import GeometryCollection, MultiLineString, MultiPoint
from shapely.geometry.base import BaseGeometry
from shapely.testing import assert_geometries_equal
from shapely.tests.common import (
    all_types,
    empty as empty_geometry_collection,
    empty_line_string,
    empty_line_string_z,
    empty_point,
    empty_point_z,
    empty_polygon,
    equal_geometries_abnormally_yield_unequal,
    geometry_collection,
    geometry_collection_z,
    ignore_invalid,
    line_string,
    line_string_m,
    line_string_nan,
    line_string_z,
    line_string_zm,
    linear_ring,
    multi_line_string,
    multi_line_string_z,
    multi_point,
    multi_point_z,
    multi_polygon,
    multi_polygon_z,
    point,
    point_m,
    point_z,
    point_zm,
    polygon,
    polygon_with_hole,
    polygon_with_hole_z,
    polygon_z,
)

MULTIPOLY_INVALID_1_COLLAPSING_LINE = MultiPolygon(
    [
        Polygon([(0, 0), (0, 10), (10, 0), (10, 10), (0, 0)]),
        Polygon([(1, 1), (2, 1), (3, 1)]),
    ]
)
# Two touching boxes: merging them creates an invalid MultiPolygon (touching rings)
BOX0_5 = shapely.box(0, 0, 5, 5)
BOX5_10 = shapely.box(5, 0, 10, 5)
TOUCHING_POLYGONS = [BOX0_5, BOX5_10]


def test_collection_extract():
    """Base tests."""
    # Test None input
    # ---------------
    assert collection_extract(None, 1) is None
    assert collection_extract([None], 1) == [None]

    # None elements in array input are preserved
    result = collection_extract([None, Point((0, 0))], 1)
    assert isinstance(result, np.ndarray)
    assert result[0] is None
    assert result[1] == Point((0, 0))

    # Empty geometry input
    assert collection_extract(Polygon(), 3) == Polygon()
    assert collection_extract(Polygon(), 1) == Point()

    # Test dealing with points
    # ------------------------
    point = Point((0, 0))
    multipoint = MultiPoint([point, point])
    assert collection_extract(point, 1) == point
    assert collection_extract(multipoint, 1) == multipoint
    # No lines in a multipoint -> empty multitype of the asked type
    assert collection_extract(multipoint, 2) == MultiLineString()

    # Test dealing with 0 dim array/scalar
    # ------------------------------------
    assert collection_extract(np.array(point), 1) == point

    # Test dealing with mixed geometries
    # ----------------------------------
    line = LineString([(0, 0), (0, 1)])
    poly1 = shapely.box(0, 0, 1, 1)
    poly2 = shapely.box(2, 0, 3, 1)
    poly3 = shapely.box(4, 0, 5, 1)
    multipoly = MultiPolygon([poly2, poly3])
    geometrycoll = GeometryCollection([point, line, poly1, multipoly])
    assert collection_extract(geometrycoll, 1) == point
    assert collection_extract(geometrycoll, BaseGeometryType.POINTS) == point
    assert collection_extract(geometrycoll, 2) == line
    assert collection_extract(geometrycoll, BaseGeometryType.LINES) == line
    assert collection_extract(geometrycoll, 3) == shapely.MultiPolygon(
        [poly1, poly2, poly3]
    )
    assert collection_extract(
        geometrycoll, BaseGeometryType.POLYGONS
    ) == shapely.MultiPolygon([poly1, poly2, poly3])

    # Test dealing with deeper nested geometries
    # ------------------------------------------
    assert collection_extract(
        shapely.GeometryCollection(geometrycoll), 3
    ) == shapely.MultiPolygon([poly1, poly2, poly3])

    # Test dealing with single element ndarray (0 dimension)
    # ------------------------------------------------------
    assert collection_extract(np.array(point), 1) == point
    assert collection_extract(np.array(multipoint), 1) == multipoint
    assert collection_extract(np.array(multipoint), 2) == MultiLineString()

    assert collection_extract(np.array(geometrycoll), 1) == point
    assert collection_extract(np.array(geometrycoll), BaseGeometryType.POINTS) == point

    # Test dealing with empty parts in a geometrycollection
    # ------------------------------------------------------
    # Empty parts are dropped before merging, like collect does: shapely cannot
    # create multi-geometries with empty members. A single remaining part is
    # returned as-is.
    assert collection_extract(GeometryCollection([Point(), point]), 1) == point
    assert collection_extract(GeometryCollection([Polygon(), poly1]), 3) == poly1
    # An empty nested collection must not change the result
    assert (
        collection_extract(GeometryCollection([GeometryCollection(), point]), 1)
        == point
    )
    # All parts empty -> empty multitype of the asked type (collection input)
    assert collection_extract(GeometryCollection([Point(), Point()]), 1) == MultiPoint()
    assert (
        collection_extract(GeometryCollection([Polygon(), Polygon()]), 3)
        == MultiPolygon()
    )


@pytest.mark.parametrize("input_type", ["ndarray", "list"])
def test_collection_extract_geometries(input_type):
    """Test with several geometries as input and extracting only points."""
    # Prepare test data
    point = Point((0, 0))
    multipoint = MultiPoint([point, point])
    line = LineString([(0, 0), (0, 1)])
    poly1 = shapely.box(0, 0, 1, 1)
    poly2 = shapely.box(2, 0, 3, 1)
    poly3 = shapely.box(4, 0, 5, 1)
    multipoly = MultiPolygon([poly2, poly3])
    geometrycoll = GeometryCollection([point, line, poly1, multipoly])
    input = [point, multipoint, line, poly1, multipoly, geometrycoll]
    if input_type == "ndarray":
        input = np.array(input)

    # Run test
    # Shallow snapshot: geometries are immutable, so element identity is
    # sufficient to detect the input being written to.
    before = list(input)
    result = collection_extract(input, base_geometrytype=1)

    # Check result
    assert result is not None
    assert isinstance(result, np.ndarray)
    assert len(result) == len(input)
    assert result[0] == point
    assert result[1] == multipoint
    # No points in these geometries -> empty point geometry: atomic input gives an
    # empty atomic geometry, multi input an empty multitype
    assert result[2] == Point()
    assert result[3] == Point()
    assert result[4] == MultiPoint()
    assert result[5] == point

    # The input must not be modified
    after = list(input)
    assert len(after) == len(before)
    for b, a in zip(before, after, strict=True):
        assert a is b


def test_collection_extract_geometries_base_geometrytypes():
    """Extract different base geometry types from GeometryCollections."""
    # Prepare test data
    point = Point((0, 0))
    line = LineString([(0, 0), (0, 1)])
    poly1 = shapely.box(0, 0, 1, 1)
    poly2 = shapely.box(2, 0, 3, 1)
    poly3 = shapely.box(4, 0, 5, 1)
    multipoly = MultiPolygon([poly2, poly3])
    geometrycoll = GeometryCollection([point, line, poly1, multipoly])
    input = [geometrycoll] * 4
    base_geometrytypes = [0, 1, 2, 3]

    # Run test
    result = collection_extract(input, base_geometrytype=base_geometrytypes)

    # Check result
    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result[0] == geometrycoll
    assert result[1] == point
    assert result[2] == line
    # Multipart parts are flattened and merged into a single multigeometry.
    assert result[3] == MultiPolygon([poly1, poly2, poly3])
    assert result[3] == collection_extract(geometrycoll, 3)


def test_collection_extract_invalid_params():
    """Test collection_extract with invalid parameters."""
    with pytest.raises(ValueError, match="Invalid value for base_geometrytype: 5"):
        collection_extract(Point((0, 0)), base_geometrytype=5)
    with pytest.raises(ValueError, match="Invalid value for base_geometrytype: -5"):
        collection_extract(Point((0, 0)), base_geometrytype=-5)
    with pytest.raises(ValueError, match="Invalid value for base_geometrytype: None"):
        collection_extract(Point((0, 0)), base_geometrytype=None)
    with pytest.raises(ValueError, match="Invalid type for base_geometrytype"):
        collection_extract(Point((0, 0)), base_geometrytype="invalid")
    # bool is a subclass of int, but is not a valid base_geometrytype
    with pytest.raises(ValueError, match="Invalid type for base_geometrytype"):
        collection_extract(Point((0, 0)), base_geometrytype=True)
    with pytest.raises(ValueError, match="Invalid type for base_geometrytype"):
        collection_extract(Point((0, 0)), base_geometrytype=False)

    # Test lists of different length for geometries vs. base_geometrytypes
    with pytest.raises(
        ValueError,
        match="geometry and base_geometrytype are arraylike, so len must be equal",
    ):
        collection_extract([Point((0, 0))], base_geometrytype=[1, 2])
    with pytest.raises(
        ValueError, match="single geometry passed, but base_geometrytype is arraylike"
    ):
        collection_extract(Point((0, 0)), base_geometrytype=[1, 2])


@pytest.mark.parametrize(
    "collection_poly, expected_result",
    [
        # Adjacent polygons: result stays a GeometryCollection, because a multipolygon
        # where outer rings have a common border is not valid
        (
            GeometryCollection(TOUCHING_POLYGONS),
            GeometryCollection(TOUCHING_POLYGONS),
        ),
        # Disjoint polygons: result is a MultiPolygon
        (
            GeometryCollection([shapely.box(0, 0, 4, 5), BOX5_10]),
            MultiPolygon([shapely.box(0, 0, 4, 5), BOX5_10]),
        ),
    ],
    ids=["adjacent", "disjoint"],
)
def test_collection_extract_polygons(collection_poly, expected_result):
    """Test collection_extract for polygons."""
    # Extract polygons
    result = collection_extract(collection_poly, base_geometrytype=3)

    assert result == expected_result

    # Same check with arraylike input: a GeometryCollection result must be kept
    # per row (not replaced by an empty geometry), and None inputs stay None.
    result = collection_extract(
        np.array([collection_poly, None], dtype=object), base_geometrytype=3
    )
    assert isinstance(result, np.ndarray)
    assert result[0] == expected_result
    assert result[1] is None

    # Also when the collection yielding the result is nested.
    nested = GeometryCollection([collection_poly])
    result = collection_extract(np.array([nested], dtype=object), base_geometrytype=3)
    assert isinstance(result, np.ndarray)
    assert result[0] == expected_result


@pytest.mark.parametrize(
    "parts",
    [
        # Touching polygons: merging them creates an invalid MultiPolygon
        TOUCHING_POLYGONS,
        # Contains a degenerate polygon that collapses to a line during
        # make_valid. The line should be removed from the output.
        list(MULTIPOLY_INVALID_1_COLLAPSING_LINE.geoms),
    ],
    ids=["adjacent", "collapsing"],
)
@pytest.mark.parametrize(
    "on_invalid, expected_type",
    [
        ("geometrycollection", GeometryCollection),
        ("keep", MultiPolygon),
        # Both make_valid options are routed through collection_extract(
        # base_geometrytype=3), so the output is always polygon-only
        ("make_valid_linework", (Polygon, MultiPolygon)),
        ("make_valid_structure", (Polygon, MultiPolygon)),
    ],
    ids=["geometrycollection", "keep", "make_valid_linework", "make_valid_structure"],
)
def test_collection_extract_on_invalid(on_invalid, expected_type, parts):
    """Test the on_invalid parameter of collection_extract with invalid results."""
    result = collection_extract(
        GeometryCollection(parts), base_geometrytype=3, on_invalid=on_invalid
    )

    assert isinstance(result, BaseGeometry)
    assert isinstance(result, expected_type)
    if on_invalid.startswith("make_valid"):
        assert result.is_valid


def test_collection_extract_on_invalid_raise():
    """Test that on_invalid='raise' raises ValueError for adjacent polygons."""
    with pytest.raises(ValueError, match="Invalid MultiPolygon"):
        collection_extract(
            GeometryCollection(TOUCHING_POLYGONS),
            base_geometrytype=3,
            on_invalid="raise",
        )


def test_collection_extract_on_invalid_warn():
    """Test that on_invalid='warn' issues a warning and returns the invalid geometry."""
    with pytest.warns(UserWarning, match="Invalid MultiPolygon"):
        result = collection_extract(
            GeometryCollection(TOUCHING_POLYGONS),
            base_geometrytype=3,
            on_invalid="warn",
        )
    assert isinstance(result, MultiPolygon)
    assert not result.is_valid


def test_collection_extract_on_invalid_invalid_value():
    """Test that an invalid on_invalid value raises ValueError."""
    with pytest.raises(ValueError, match="Invalid value for on_invalid"):
        collection_extract(
            GeometryCollection(TOUCHING_POLYGONS),
            base_geometrytype=3,
            on_invalid=cast("Any", "invalid_value"),
        )

    # The value must be validated even when no MultiPolygon is created
    with pytest.raises(ValueError, match="Invalid value for on_invalid"):
        collection_extract(
            Point(0, 0), base_geometrytype=1, on_invalid=cast("Any", "invalid_value")
        )
    with pytest.raises(ValueError, match="Invalid value for on_invalid"):
        collection_extract(
            np.array([Point(0, 0)]),
            base_geometrytype=1,
            on_invalid=cast("Any", "invalid_value"),
        )
    with pytest.raises(ValueError, match="Invalid value for on_invalid"):
        collection_extract(
            [Point(0, 0)],
            base_geometrytype=[1],
            on_invalid=cast("Any", "invalid_value"),
        )


def test_collection_extract_multi_consistency():
    """Single geometry input and arraylike rows must give the same result."""
    poly_a = shapely.box(0, 0, 10, 10)
    poly_b = shapely.box(10, 0, 20, 10)  # touches poly_a
    poly_c = shapely.box(30, 0, 40, 10)
    inputs = [
        (MultiPolygon([poly_a, poly_c]), 3),  # valid
        (MultiPolygon([poly_a, poly_b]), 3),  # invalid: touching rings
        (MultiPolygon(), 3),  # empty
        (MultiPoint([(0, 0), (1, 1)]), 1),  # valid
        (MultiPoint(), 1),  # empty
        (MultiLineString([[(0, 0), (1, 1)]]), 2),  # valid
        (MultiLineString(), 2),  # empty
        (MultiPolygon([poly_a, poly_c]), 1),  # wrong type
    ]
    for geometry, base_geometrytype in inputs:
        single = collection_extract(geometry, base_geometrytype)
        result = collection_extract(
            np.array([geometry], dtype=object), base_geometrytype
        )
        assert isinstance(result, np.ndarray)
        assert result[0] == single


def test_collection_extract_single_edge_cases():
    """Test _collection_extract_single edge cases: None input and 0-dim ndarray."""
    # None input returns None
    assert _collection_extract_single(None, 1) is None

    # 0-dim ndarray raises an error
    point = Point((0, 0))
    with pytest.raises(
        ValueError, match="input geometry is a 1-element ndarray, extract it using"
    ):
        _collection_extract_single(cast("Any", np.array(point)), 2)


@pytest.mark.parametrize(
    "base_geometrytype_id, geometries, expected_type, expected_count",
    [
        (
            1,
            [Point((0, 0)), Point((1, 1)), Point((2, 2)), LineString([(0, 0), (0, 1)])],
            MultiPoint,
            3,
        ),
        (
            2,
            [
                LineString([(0, 0), (0, 1)]),
                LineString([(1, 1), (1, 2)]),
                LineString([(2, 2), (2, 3)]),
                Point((0, 0)),
            ],
            MultiLineString,
            3,
        ),
    ],
)
def test_collection_extract_collection_multiple_parts(
    base_geometrytype_id, geometries, expected_type, expected_count
):
    """Test extracting multiple parts of the same type from a GeometryCollection.

    Multiple points/linestrings should be merged into a single
    MultiPoint/MultiLineString.
    """
    coll = GeometryCollection(geometries)
    result = collection_extract(coll, base_geometrytype_id)
    assert isinstance(result, expected_type)
    assert len(result.geoms) == expected_count


def test_get_num_points():
    actual = shapely.get_num_points(all_types + (None,)).tolist()
    assert actual == [0, 3, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]


def test_get_num_interior_rings():
    actual = shapely.get_num_interior_rings(all_types + (None,)).tolist()
    assert actual == [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]


def test_get_num_geometries():
    actual = shapely.get_num_geometries(all_types + (None,)).tolist()
    assert actual == [1, 1, 1, 1, 1, 2, 1, 2, 2, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0]


@pytest.mark.parametrize(
    "geom",
    [
        point,
        polygon,
        multi_point,
        multi_line_string,
        multi_polygon,
        geometry_collection,
    ],
)
def test_get_point_non_linestring(geom):
    actual = shapely.get_point(geom, [0, 2, -1])
    assert shapely.is_missing(actual).all()


@pytest.mark.parametrize("geom", [line_string, linear_ring])
def test_get_point(geom):
    n = shapely.get_num_points(geom)
    actual = shapely.get_point(geom, [0, -n, n, -(n + 1)])
    assert_geometries_equal(actual[0], actual[1])
    assert shapely.is_missing(actual[2:4]).all()


@pytest.mark.parametrize(
    "geom",
    [
        point,
        line_string,
        linear_ring,
        multi_point,
        multi_line_string,
        multi_polygon,
        geometry_collection,
    ],
)
def test_get_exterior_ring_non_polygon(geom):
    actual = shapely.get_exterior_ring(geom)
    assert shapely.is_missing(actual).all()


def test_get_exterior_ring():
    actual = shapely.get_exterior_ring([polygon, polygon_with_hole])
    assert (shapely.get_type_id(actual) == shapely.GeometryType.LINEARRING).all()


@pytest.mark.parametrize(
    "geom",
    [
        point,
        line_string,
        linear_ring,
        multi_point,
        multi_line_string,
        multi_polygon,
        geometry_collection,
    ],
)
def test_get_interior_ring_non_polygon(geom):
    actual = shapely.get_interior_ring(geom, [0, 2, -1])
    assert shapely.is_missing(actual).all()


def test_get_interior_ring():
    actual = shapely.get_interior_ring(polygon_with_hole, [0, -1, 1, -2])
    assert_geometries_equal(actual[0], actual[1])
    assert shapely.is_missing(actual[2:4]).all()


@pytest.mark.parametrize("geom", [point, line_string, linear_ring, polygon])
def test_get_geometry_simple(geom):
    actual = shapely.get_geometry(geom, [0, -1, 1, -2])
    assert_geometries_equal(actual[0], actual[1])
    assert shapely.is_missing(actual[2:4]).all()


@pytest.mark.parametrize(
    "geom", [multi_point, multi_line_string, multi_polygon, geometry_collection]
)
def test_get_geometry_collection(geom):
    n = shapely.get_num_geometries(geom)
    actual = shapely.get_geometry(geom, [0, -n, n, -(n + 1)])
    assert_geometries_equal(actual[0], actual[1])
    assert shapely.is_missing(actual[2:4]).all()


def test_get_type_id():
    actual = shapely.get_type_id(all_types + (None,)).tolist()
    assert actual == [0, 1, 2, 3, 3, 4, 5, 6, 7, 7, 0, 1, 3, 4, 5, 6, 4, 5, 6, 7, -1]


def test_get_dimensions():
    actual = shapely.get_dimensions(all_types + (None,)).tolist()
    assert actual == [0, 1, 1, 2, 2, 0, 1, 2, 1, -1, 0, 1, 2, 0, 1, 2, 0, 1, 2, 1, -1]


def test_get_coordinate_dimension():
    actual = shapely.get_coordinate_dimension([point, point_z, None]).tolist()
    assert actual == [2, 3, -1]


def test_get_num_coordinates():
    actual = shapely.get_num_coordinates(all_types + (None,)).tolist()
    assert actual == [1, 3, 5, 5, 10, 2, 2, 10, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]


def test_get_srid():
    """All geometry types have no SRID by default; None returns -1"""
    actual = shapely.get_srid(all_types + (None,)).tolist()
    assert actual == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1]


def test_get_set_srid():
    actual = shapely.set_srid(point, 4326)
    assert shapely.get_srid(point) == 0
    assert shapely.get_srid(actual) == 4326


@pytest.mark.parametrize(
    "func",
    [
        shapely.get_x,
        shapely.get_y,
        shapely.get_z,
        pytest.param(
            shapely.get_m,
            marks=pytest.mark.skipif(
                shapely.geos_version < (3, 12, 0), reason="GEOS < 3.12"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "geom",
    np.array(all_types)[shapely.get_type_id(all_types) != shapely.GeometryType.POINT],
)
def test_get_xyz_no_point(func, geom):
    assert np.isnan(func(geom))


def test_get_x():
    assert shapely.get_x([point, point_z]).tolist() == [2.0, 2.0]


def test_get_y():
    assert shapely.get_y([point, point_z]).tolist() == [3.0, 3.0]


def test_get_z():
    assert shapely.get_z([point_z]).tolist() == [4.0]


def test_get_z_2d():
    assert np.isnan(shapely.get_z(point))


@pytest.mark.skipif(
    shapely.geos_version < (3, 12, 0),
    reason="M coordinates not supported with GEOS < 3.12",
)
def test_get_m():
    assert shapely.get_m([point_m, point_zm]).tolist() == [5.0, 5.0]
    assert np.isnan(shapely.get_m(point))
    assert np.isnan(shapely.get_m(point_z))


@pytest.mark.parametrize("geom", all_types)
def test_new_from_wkt(geom):
    actual = shapely.from_wkt(str(geom))
    if equal_geometries_abnormally_yield_unequal(geom):
        # abnormal test
        with pytest.raises(AssertionError):
            assert_geometries_equal(actual, geom)
    else:
        # normal test
        assert_geometries_equal(actual, geom)


def test_adapt_ptr_raises():
    point = Point(2, 2)
    with pytest.raises(AttributeError):
        point._geom += 1


@pytest.mark.parametrize("geom", all_types)
def test_set_unique(geom):
    a = {geom, shapely.transform(geom, lambda x: x)}
    assert len(a) == 1


def test_set_nan():
    # Although NaN != NaN, you cannot have multiple "NaN" points in a set
    # This is because "NaN" coordinates in a geometry are considered as equal.
    with ignore_invalid():
        a = set(shapely.linestrings([[[np.nan, np.nan], [np.nan, np.nan]]] * 10))
    assert len(a) == 1  # same objects: NaN == NaN (as geometry coordinates)


def test_set_nan_same_objects():
    # You can't put identical objects in a set.
    # x = float("nan"); set([x, x]) also returns a set with 1 element
    a = set([line_string_nan] * 10)
    assert len(a) == 1


@pytest.mark.parametrize(
    "geom",
    [
        point,
        multi_point,
        line_string,
        multi_line_string,
        polygon,
        multi_polygon,
        geometry_collection,
        empty_point,
        empty_line_string,
        empty_polygon,
        empty_geometry_collection,
        np.array([None]),
        np.empty_like(np.array([None])),
    ],
)
def test_get_parts(geom):
    expected_num_parts = shapely.get_num_geometries(geom)
    if expected_num_parts == 0:
        expected_parts = []
    else:
        expected_parts = shapely.get_geometry(geom, range(expected_num_parts))

    parts = shapely.get_parts(geom)
    assert len(parts) == expected_num_parts
    assert_geometries_equal(parts, expected_parts)


def test_get_parts_array():
    # note: this also verifies that None is handled correctly
    # in the mix; internally it returns -1 for count of geometries
    geom = np.array([None, empty_line_string, multi_point, point, multi_polygon])
    expected_parts = []
    for g in geom:
        for i in range(shapely.get_num_geometries(g)):
            expected_parts.append(shapely.get_geometry(g, i))

    parts = shapely.get_parts(geom)
    assert len(parts) == len(expected_parts)
    assert_geometries_equal(parts, expected_parts)


def test_get_parts_geometry_collection_multi():
    """On the first pass, the individual Multi* geometry objects are returned
    from the collection.  On the second pass, the individual singular geometry
    objects within those are returned.
    """
    geom = shapely.geometrycollections([multi_point, multi_line_string, multi_polygon])
    expected_num_parts = shapely.get_num_geometries(geom)
    expected_parts = shapely.get_geometry(geom, range(expected_num_parts))

    parts = shapely.get_parts(geom)
    assert len(parts) == expected_num_parts
    assert_geometries_equal(parts, expected_parts)

    expected_subparts = []
    for g in np.asarray(expected_parts):
        for i in range(shapely.get_num_geometries(g)):
            expected_subparts.append(shapely.get_geometry(g, i))

    subparts = shapely.get_parts(parts)
    assert len(subparts) == len(expected_subparts)
    assert_geometries_equal(subparts, expected_subparts)
    recursive_parts = shapely.get_parts(geom, recursive=True)
    assert len(recursive_parts) == len(expected_subparts)
    assert_geometries_equal(recursive_parts, expected_subparts)


def test_recursive_extraction_geometry_collection_multi():
    point = shapely.geometry.Point(1, 2)
    polygon1 = shapely.geometry.Polygon([(0, 0), (1, 1), (1, 0)])
    polygon2 = shapely.geometry.Polygon([(2, 2), (3, 3), (3, 2)])
    multipolygon = shapely.geometry.MultiPolygon([polygon1, polygon2])
    geom = shapely.geometry.GeometryCollection([point, multipolygon])
    parts = shapely.get_parts(geom, recursive=True)
    expected = [point, polygon1, polygon2]
    assert len(parts) == len(expected)
    assert_geometries_equal(parts, expected)


def test_get_parts_return_index():
    geom = np.array([multi_point, point, multi_polygon])
    expected_parts = []
    expected_index = []
    for i, g in enumerate(geom):
        for j in range(shapely.get_num_geometries(g)):
            expected_parts.append(shapely.get_geometry(g, j))
            expected_index.append(i)

    parts, index = shapely.get_parts(geom, return_index=True)
    assert len(parts) == len(expected_parts)
    assert_geometries_equal(parts, expected_parts)
    assert np.array_equal(index, expected_index)


@pytest.mark.parametrize(
    "geom",
    ([[None]], [[empty_point]], [[multi_point]], [[multi_point, multi_line_string]]),
)
def test_get_parts_invalid_dimensions(geom):
    """Only 1D inputs are supported"""
    with pytest.raises(ValueError, match="Array should be one dimensional"):
        shapely.get_parts(geom)


@pytest.mark.parametrize("geom", [point, line_string, polygon])
def test_get_parts_non_multi(geom):
    """Non-multipart geometries should be returned identical to inputs"""
    assert_geometries_equal(geom, shapely.get_parts(geom))


@pytest.mark.parametrize("geom", [None, [None], []])
def test_get_parts_None(geom):
    assert len(shapely.get_parts(geom)) == 0


@pytest.mark.parametrize("geom", ["foo", ["foo"], 42])
def test_get_parts_invalid_geometry(geom):
    with pytest.raises(TypeError, match="One of the arguments is of incorrect type"):
        shapely.get_parts(geom)


def test_get_parts_deprecate_positional():
    with pytest.deprecated_call(
        match="positional argument `return_index` for `get_parts` is deprecated"
    ):
        shapely.get_parts(multi_point, False)


def test_get_parts_recursive_return_index():
    point = shapely.geometry.Point(1, 2)
    polygon1 = shapely.geometry.Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])
    polygon2 = shapely.geometry.Polygon([(2, 2), (3, 2), (3, 3), (2, 3), (2, 2)])
    multi_polygon = shapely.geometry.MultiPolygon([polygon1, polygon2])
    geometry_collection = shapely.geometry.GeometryCollection([point, multi_polygon])
    geoms = [point, geometry_collection]

    parts, indexes = shapely.get_parts(geoms, return_index=True, recursive=True)
    expected_parts = [point, point, polygon1, polygon2]
    expected_indexes = [0, 1, 1, 1]
    assert_geometries_equal(parts, expected_parts)
    assert np.array_equal(indexes, expected_indexes)


def test_get_parts_recursive_nested_collections():
    point = shapely.geometry.Point(1, 2)
    polygon1 = shapely.geometry.Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])
    polygon2 = shapely.geometry.Polygon([(2, 2), (3, 2), (3, 3), (2, 3), (2, 2)])
    multi_polygon = shapely.geometry.MultiPolygon([polygon1, polygon2])
    inner_collection = shapely.geometry.GeometryCollection([point, multi_polygon])
    outer_collection = shapely.geometry.GeometryCollection([inner_collection])

    parts = shapely.get_parts(outer_collection, recursive=True)
    expected_parts = [point, polygon1, polygon2]
    assert_geometries_equal(parts, expected_parts)


def test_get_parts_recursive_empty_inputs():
    empty_geometry_collection = shapely.GeometryCollection([])
    empty_multi_polygon = shapely.MultiPolygon([])
    geoms = [empty_geometry_collection, empty_multi_polygon, None]
    parts, indexes = shapely.get_parts(geoms, recursive=True, return_index=True)
    assert len(parts) == 0
    assert len(indexes) == 0
    assert parts.dtype == np.object_
    assert indexes.dtype == np.intp


@pytest.mark.parametrize(
    "geom",
    [
        point,
        multi_point,
        line_string,
        multi_line_string,
        polygon,
        multi_polygon,
        geometry_collection,
        empty_point,
        empty_line_string,
        empty_polygon,
        empty_geometry_collection,
        None,
    ],
)
def test_get_rings(geom):
    if (shapely.get_type_id(geom) != shapely.GeometryType.POLYGON) or shapely.is_empty(
        geom
    ):
        rings = shapely.get_rings(geom)
        assert len(rings) == 0
    else:
        rings = shapely.get_rings(geom)
        assert len(rings) == 1
        assert rings[0] == shapely.get_exterior_ring(geom)


def test_get_rings_holes():
    rings = shapely.get_rings(polygon_with_hole)
    assert len(rings) == 2
    assert rings[0] == shapely.get_exterior_ring(polygon_with_hole)
    assert rings[1] == shapely.get_interior_ring(polygon_with_hole, 0)


def test_get_rings_return_index():
    geom = np.array([polygon, None, empty_polygon, polygon_with_hole])
    expected_parts = []
    expected_index = []
    for i, g in enumerate(geom):
        if g is None or shapely.is_empty(g):
            continue
        expected_parts.append(shapely.get_exterior_ring(g))
        expected_index.append(i)
        for j in range(shapely.get_num_interior_rings(g)):
            expected_parts.append(shapely.get_interior_ring(g, j))
            expected_index.append(i)

    parts, index = shapely.get_rings(geom, return_index=True)
    assert len(parts) == len(expected_parts)
    assert_geometries_equal(parts, expected_parts)
    assert np.array_equal(index, expected_index)


@pytest.mark.parametrize("geom", [[[None]], [[polygon]]])
def test_get_rings_invalid_dimensions(geom):
    """Only 1D inputs are supported"""
    with pytest.raises(ValueError, match="Array should be one dimensional"):
        shapely.get_parts(geom)


def test_get_rings_deprecate_positional():
    with pytest.deprecated_call(
        match="positional argument `return_index` for `get_rings` is deprecated"
    ):
        shapely.get_rings(polygon, False)


def test_get_precision():
    geometries = all_types + (point_z, empty_point, empty_line_string, empty_polygon)
    # default is 0
    actual = shapely.get_precision(geometries).tolist()
    assert actual == [0] * len(geometries)

    geometry = shapely.set_precision(geometries, 1)
    actual = shapely.get_precision(geometry).tolist()
    assert actual == [1] * len(geometries)


def test_get_precision_none():
    assert np.all(np.isnan(shapely.get_precision([None])))


@pytest.mark.parametrize("mode", ("valid_output", "pointwise", "keep_collapsed"))
def test_set_precision(mode):
    initial_geometry = Point(0.9, 0.9)
    assert shapely.get_precision(initial_geometry) == 0

    geometry = shapely.set_precision(initial_geometry, 0, mode=mode)
    assert shapely.get_precision(geometry) == 0
    assert_geometries_equal(geometry, initial_geometry)

    geometry = shapely.set_precision(initial_geometry, 1, mode=mode)
    assert shapely.get_precision(geometry) == 1
    assert_geometries_equal(geometry, Point(1, 1))
    # original should remain unchanged
    assert_geometries_equal(initial_geometry, Point(0.9, 0.9))


def test_set_precision_drop_coords():
    # setting precision of 0 will not drop duplicated points in original
    geometry = shapely.set_precision(LineString([(0, 0), (0, 0), (0, 1), (1, 1)]), 0)
    assert_geometries_equal(geometry, LineString([(0, 0), (0, 0), (0, 1), (1, 1)]))

    # setting precision will remove duplicated points
    geometry = shapely.set_precision(geometry, 1)
    assert_geometries_equal(geometry, LineString([(0, 0), (0, 1), (1, 1)]))


@pytest.mark.parametrize("mode", ("valid_output", "pointwise", "keep_collapsed"))
def test_set_precision_z(mode):
    geometry = shapely.set_precision(Point(0.9, 0.9, 0.9), 1, mode=mode)
    assert shapely.get_precision(geometry) == 1
    assert_geometries_equal(geometry, Point(1, 1, 0.9))


@pytest.mark.parametrize("mode", ("valid_output", "pointwise", "keep_collapsed"))
def test_set_precision_nan(mode):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # GEOS emits warnings
        actual = shapely.set_precision(line_string_nan, 1, mode=mode)
        assert_geometries_equal(actual, line_string_nan)


def test_set_precision_none():
    assert shapely.set_precision(None, 0) is None


def test_set_precision_grid_size_nan():
    assert shapely.set_precision(Point(0.9, 0.9), np.nan) is None


@pytest.mark.parametrize(
    "geometry,mode,expected",
    [
        (
            Polygon([(2, 2), (4, 2), (3.2, 3), (4, 4), (2, 4), (2.8, 3), (2, 2)]),
            "valid_output",
            MultiPolygon(
                [
                    Polygon([(4, 2), (2, 2), (3, 3), (4, 2)]),
                    Polygon([(2, 4), (4, 4), (3, 3), (2, 4)]),
                ]
            ),
        ),
        (
            Polygon([(2, 2), (4, 2), (3.2, 3), (4, 4), (2, 4), (2.8, 3), (2, 2)]),
            "pointwise",
            Polygon([(2, 2), (4, 2), (3, 3), (4, 4), (2, 4), (3, 3), (2, 2)]),
        ),
        (
            Polygon([(2, 2), (4, 2), (3.2, 3), (4, 4), (2, 4), (2.8, 3), (2, 2)]),
            "keep_collapsed",
            MultiPolygon(
                [
                    Polygon([(4, 2), (2, 2), (3, 3), (4, 2)]),
                    Polygon([(2, 4), (4, 4), (3, 3), (2, 4)]),
                ]
            ),
        ),
        (LineString([(0, 0), (0.1, 0.1)]), "valid_output", LineString()),
        (
            LineString([(0, 0), (0.1, 0.1)]),
            "pointwise",
            LineString([(0, 0), (0, 0)]),
        ),
        (
            LineString([(0, 0), (0.1, 0.1)]),
            "keep_collapsed",
            LineString([(0, 0), (0, 0)]),
        ),
        (
            LinearRing([(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1), (0, 0)]),
            "valid_output",
            LinearRing(),
        ),
        (
            LinearRing([(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1), (0, 0)]),
            "pointwise",
            LinearRing([(0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]),
        ),
        (
            LinearRing([(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1), (0, 0)]),
            "keep_collapsed",
            # See https://trac.osgeo.org/geos/ticket/1135#comment:5
            LineString([(0, 0), (0, 0), (0, 0)]),
        ),
        (
            Polygon([(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1), (0, 0)]),
            "valid_output",
            Polygon(),
        ),
        (
            Polygon([(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1), (0, 0)]),
            "pointwise",
            Polygon([(0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]),
        ),
        (
            Polygon([(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1), (0, 0)]),
            "keep_collapsed",
            Polygon(),
        ),
    ],
)
def test_set_precision_collapse(geometry, mode, expected):
    """Lines and polygons collapse to empty geometries if vertices are too close"""
    actual = shapely.set_precision(geometry, 1, mode=mode)
    # force to 2D because of various dimension issues; GEOS GH-1152
    assert_geometries_equal(shapely.force_2d(actual), expected, normalize=True)


def test_set_precision_intersection():
    """Operations should use the most precise precision grid size of the inputs"""

    box1 = shapely.normalize(shapely.box(0, 0, 0.9, 0.9))
    box2 = shapely.normalize(shapely.box(0.75, 0, 1.75, 0.75))

    assert shapely.get_precision(shapely.intersection(box1, box2)) == 0

    # GEOS will use and keep the most precise precision grid size
    box1 = shapely.set_precision(box1, 0.5)
    box2 = shapely.set_precision(box2, 1)
    out = shapely.intersection(box1, box2)
    assert shapely.get_precision(out) == 0.5
    assert_geometries_equal(out, LineString([(1, 1), (1, 0)]))


@pytest.mark.parametrize("preserve_topology", [False, True])
def set_precision_preserve_topology(preserve_topology):
    # the preserve_topology kwarg is deprecated (ignored)
    with pytest.warns(UserWarning):
        actual = shapely.set_precision(
            LineString([(0, 0), (0.1, 0.1)]),
            1.0,
            preserve_topology=preserve_topology,
        )
    assert_geometries_equal(shapely.force_2d(actual), LineString())


@pytest.mark.parametrize("flags", [np.array([0, 1]), 4, "foo"])
def set_precision_illegal_flags(flags):
    # the preserve_topology kwarg is deprecated (ignored)
    with pytest.raises((ValueError, TypeError)):
        shapely.lib.set_precision(line_string, 1.0, flags)


def test_empty():
    """Compatibility with empty_like, see GH373"""
    g = np.empty_like(np.array([None, None]))
    assert shapely.is_missing(g).all()


# corresponding to geometry_collection_z:
geometry_collection_2 = shapely.geometrycollections([point, line_string])


@pytest.mark.parametrize(
    "geom,expected",
    [
        (point, point),
        (point_z, point),
        (empty_point, empty_point),
        (empty_point_z, empty_point),
        (line_string, line_string),
        (line_string_z, line_string),
        (empty_line_string, empty_line_string),
        (empty_line_string_z, empty_line_string),
        (polygon, polygon),
        (polygon_z, polygon),
        (polygon_with_hole, polygon_with_hole),
        (polygon_with_hole_z, polygon_with_hole),
        (multi_point, multi_point),
        (multi_point_z, multi_point),
        (multi_line_string, multi_line_string),
        (multi_line_string_z, multi_line_string),
        (multi_polygon, multi_polygon),
        (multi_polygon_z, multi_polygon),
        (geometry_collection_2, geometry_collection_2),
        (geometry_collection_z, geometry_collection_2),
    ],
)
def test_force_2d(geom, expected):
    actual = shapely.force_2d(geom)
    assert shapely.get_coordinate_dimension(actual) == 2
    assert_geometries_equal(actual, expected)


@pytest.mark.parametrize(
    "geom,expected",
    [
        (point, point_z),
        (point_z, point_z),
        (empty_point, empty_point_z),
        (empty_point_z, empty_point_z),
        (line_string, line_string_z),
        (line_string_z, line_string_z),
        (empty_line_string, empty_line_string_z),
        (empty_line_string_z, empty_line_string_z),
        (polygon, polygon_z),
        (polygon_z, polygon_z),
        (polygon_with_hole, polygon_with_hole_z),
        (polygon_with_hole_z, polygon_with_hole_z),
        (multi_point, multi_point_z),
        (multi_point_z, multi_point_z),
        (multi_line_string, multi_line_string_z),
        (multi_line_string_z, multi_line_string_z),
        (multi_polygon, multi_polygon_z),
        (multi_polygon_z, multi_polygon_z),
        (geometry_collection_2, geometry_collection_z),
        (geometry_collection_z, geometry_collection_z),
    ],
)
def test_force_3d(geom, expected):
    actual = shapely.force_3d(geom, z=4)
    assert shapely.get_coordinate_dimension(actual) == 3
    assert_geometries_equal(actual, expected)


# tests for get_segments()

p1 = [0, 0]
p2 = [1, 0]
p3 = [1, 1]
p4 = [0, 1]

z = 4
p1z = [0, 0, z]
p2z = [1, 0, z]
p3z = [1, 1, z]
p4z = [0, 1, z]

p1nan = [0, 0, np.nan]
p2nan = [1, 0, np.nan]
p3nan = [1, 1, np.nan]
p4nan = [0, 1, np.nan]


out_elbow = [LineString([p1, p2]), LineString([p2, p3])]
out_elbow_z = [LineString([p1z, p2z]), LineString([p2z, p3z])]
out_elbow_nan = [LineString([p1nan, p2nan]), LineString([p2nan, p3nan])]

out_ring = [
    LineString([p1, p2]),
    LineString([p2, p3]),
    LineString([p3, p4]),
    LineString([p4, p1]),
]
out_ring_z = [
    LineString([p1z, p2z]),
    LineString([p2z, p3z]),
    LineString([p3z, p4z]),
    LineString([p4z, p1z]),
]
out_ring_nan = [
    LineString([p1nan, p2nan]),
    LineString([p2nan, p3nan]),
    LineString([p3nan, p4nan]),
    LineString([p4nan, p1nan]),
]


@pytest.mark.parametrize(
    "geoms,expected",
    [
        [line_string, np.array(out_elbow)],
        [[line_string], np.array(out_elbow)],
        [[line_string, line_string], np.array(out_elbow + out_elbow)],
        [line_string_z, np.array(out_elbow)],
        [line_string_m, np.array(out_elbow)],
        [line_string_zm, np.array(out_elbow)],
        [linear_ring, np.array(out_ring)],
        [[line_string, linear_ring], np.array(out_elbow + out_ring)],
        [[None, empty_line_string, line_string], np.array(out_elbow)],
        [line_string_nan, line_string_nan],
        [empty_line_string, np.array([])],
    ],
)
def test_get_segments_defaults(geoms, expected):
    with ignore_invalid():
        actual = shapely.get_segments(geoms)
    assert_geometries_equal(actual, expected)
    if actual.size:
        if shapely.geos_version >= (3, 12, 0):
            assert ~shapely.has_z(actual).all()
            assert ~shapely.has_m(actual).all()


@pytest.mark.parametrize(
    "geoms,expected",
    [
        [line_string, np.array(out_elbow_nan)],
        [line_string_z, np.array(out_elbow_z)],
        [line_string_zm, np.array(out_elbow_z)],
        [
            [empty_line_string, None, line_string, line_string_z, line_string_zm],
            np.array(out_elbow_nan + out_elbow_z + out_elbow_z),
        ],
        [[empty_line_string, empty_line_string_z], np.array([])],
    ],
)
def test_get_segments_include_z(geoms, expected):
    actual = shapely.get_segments(geoms, include_z=True)
    assert_geometries_equal(actual, expected)
    if shapely.geos_version >= (3, 12, 0):
        assert shapely.has_z(actual).all()


@pytest.mark.parametrize(
    "geoms,expected",
    [
        [line_string, np.array([0, 0])],
        [[line_string], np.array([0, 0])],
        [[line_string, line_string], np.array([0, 0, 1, 1])],
        [[line_string, linear_ring], np.array([0, 0, 1, 1, 1, 1])],
        [[None, empty_line_string, line_string], np.array([2, 2])],
        [[line_string_nan, empty_line_string, line_string], np.array([0, 2, 2])],
    ],
)
def test_get_segments_return_index(geoms, expected):
    with ignore_invalid():
        _, actual = shapely.get_segments(geoms, return_index=True)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "geoms",
    [
        [[line_string, line_string]],
        np.array([[line_string], [line_string]]),
    ],
)
def test_non_1d_array(geoms):
    with pytest.raises(ValueError, match=r"Array should be one dimensional"):
        shapely.get_segments(geoms)


@pytest.mark.parametrize(
    "geoms",
    [
        [[line_string], line_string],
        [line_string, [line_string]],
    ],
)
def test_ragged_array(geoms):
    with pytest.raises(TypeError, match=r"One of the arguments is of incorrect type"):
        shapely.get_segments(geoms)


@pytest.mark.parametrize(
    "geoms",
    [
        [empty_geometry_collection, line_string],
        point,
        multi_line_string,
        polygon,
        [polygon],
        [polygon, polygon],
        np.array([polygon]),
        np.array([empty_geometry_collection, point, multi_line_string, polygon]),
    ],
)
def test_non_linear(geoms):
    with pytest.raises(ValueError, match=r"Geometry type is not supported"):
        shapely.get_segments(geoms)
