import pytest
from trinetra.zones.virtual_fence import (
    PolygonVirtualFence,
    compute_reference_point,
    point_inside_zone,
)


def test_compute_reference_point():
    """Verify reference point is strictly bottom-center of bounding box."""
    # Bbox: [x1, y1, x2, y2]
    bbox = [100, 50, 200, 250]
    ref_x, ref_y = compute_reference_point(bbox)

    assert ref_x == 150  # (100 + 200) / 2
    assert ref_y == 250  # bottom (y2)


def test_point_inside_polygon():
    """Point strictly inside the polygon zone returns True."""
    polygon = [(0, 0), (100, 0), (100, 100), (0, 100)]
    assert point_inside_zone((50, 50), polygon) is True
    assert point_inside_zone((10, 10), polygon) is True


def test_point_outside_polygon():
    """Point strictly outside the polygon zone returns False."""
    polygon = [(0, 0), (100, 0), (100, 100), (0, 100)]
    assert point_inside_zone((150, 50), polygon) is False
    assert point_inside_zone((-10, 50), polygon) is False
    assert point_inside_zone((50, 105), polygon) is False


def test_polygon_boundary_handling():
    """Points exactly on the boundary edge or vertex are treated as inside (result >= 0)."""
    polygon = [(0, 0), (100, 0), (100, 100), (0, 100)]
    # On top edge
    assert point_inside_zone((50, 0), polygon) is True
    # On corner vertex
    assert point_inside_zone((100, 100), polygon) is True
    # On right edge
    assert point_inside_zone((100, 50), polygon) is True


def test_polygon_virtual_fence_class():
    """Test PolygonVirtualFence object methods."""
    polygon = [(100, 100), (400, 100), (400, 300), (100, 300)]
    fence = PolygonVirtualFence(polygon=polygon, name="Test Zone")

    assert fence.contains_point((250, 200)) is True
    assert fence.contains_point((50, 50)) is False


def test_invalid_polygon_vertices():
    """A polygon with fewer than 3 vertices must raise ValueError."""
    with pytest.raises(ValueError):
        PolygonVirtualFence(polygon=[(0, 0), (10, 10)])
