from abc import ABC, abstractmethod
from typing import List, Sequence, Tuple
import cv2
import numpy as np


def compute_reference_point(bbox: Sequence[float]) -> Tuple[int, int]:
    """Calculate the bottom-center reference point of a bounding box.

    For people and vehicles in surveillance environments, ground-contact (feet / tires)
    occurs at the bottom center of the bounding box.

    Args:
        bbox: Bounding box in [x1, y1, x2, y2] format.

    Returns:
        Tuple[int, int]: (ref_x, ref_y) as integer pixel coordinates.
    """
    x1, y1, x2, y2 = bbox
    ref_x = int(round((float(x1) + float(x2)) / 2.0))
    ref_y = int(round(float(y2)))
    return ref_x, ref_y


def point_inside_zone(point: Tuple[float, float], polygon: Sequence[Tuple[float, float]]) -> bool:
    """Check whether a 2D point is inside (or on the boundary of) a polygon.

    Uses cv2.pointPolygonTest with integer coordinates.

    Args:
        point: (x, y) coordinates of the test point.
        polygon: List of (x, y) coordinates defining polygon vertices.

    Returns:
        bool: True if point is inside or on the boundary, False otherwise.
    """
    if len(polygon) < 3:
        return False

    poly_np = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
    result = cv2.pointPolygonTest(poly_np, (float(point[0]), float(point[1])), measureDist=False)
    # result is +1 if inside, 0 if on the edge/vertex, -1 if outside
    return result >= 0


class VirtualZone(ABC):
    """Abstract base class for spatial zones to support polygons, lines, etc."""

    @abstractmethod
    def contains_point(self, point: Tuple[float, float]) -> bool:
        """Check if point interacts with this zone."""
        pass

    @abstractmethod
    def draw(self, frame: np.ndarray, is_alert: bool = False) -> np.ndarray:
        """Render the zone on the image frame."""
        pass


class PolygonVirtualFence(VirtualZone):
    """Polygonal restricted zone / virtual fence."""

    def __init__(
        self,
        polygon: Sequence[Tuple[float, float]],
        name: str = "Restricted Zone",
        normal_color: Tuple[int, int, int] = (0, 255, 0),    # BGR Green
        alert_color: Tuple[int, int, int] = (0, 0, 255),     # BGR Red
    ):
        if len(polygon) < 3:
            raise ValueError(f"Polygon must have at least 3 vertices, got {len(polygon)}")

        self.polygon = [(float(p[0]), float(p[1])) for p in polygon]
        self.name = name
        self.normal_color = normal_color
        self.alert_color = alert_color
        self.poly_np = np.array(self.polygon, dtype=np.int32).reshape((-1, 1, 2))

    def contains_point(self, point: Tuple[float, float]) -> bool:
        """Check if point is inside or on the boundary of the polygon."""
        return point_inside_zone(point, self.polygon)

    def draw(self, frame: np.ndarray, is_alert: bool = False) -> np.ndarray:
        """Draw the polygon zone overlay on the frame.

        Args:
            frame: BGR image frame.
            is_alert: Whether an intrusion is currently occurring in this zone.

        Returns:
            np.ndarray: Frame with zone overlay.
        """
        color = self.alert_color if is_alert else self.normal_color

        # Draw semi-transparent filled polygon
        overlay = frame.copy()
        cv2.fillPoly(overlay, [self.poly_np], color)
        alpha = 0.20 if not is_alert else 0.35
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

        # Draw perimeter border line
        thickness = 3 if is_alert else 2
        cv2.polylines(frame, [self.poly_np], isClosed=True, color=color, thickness=thickness)

        # Label zone
        if len(self.polygon) > 0:
            label_x = int(self.polygon[0][0])
            label_y = max(20, int(self.polygon[0][1]) - 10)
            status_text = f"{self.name} [ALERT]" if is_alert else self.name
            cv2.putText(
                frame,
                status_text,
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        return frame


class BoundaryLine(VirtualZone):
    """Placeholder architecture class for future line-crossing detection."""

    def __init__(self, p1: Tuple[float, float], p2: Tuple[float, float], name: str = "Virtual Line"):
        self.p1 = p1
        self.p2 = p2
        self.name = name

    def contains_point(self, point: Tuple[float, float]) -> bool:
        # Future line crossing logic will check intersection with trajectory
        return False

    def draw(self, frame: np.ndarray, is_alert: bool = False) -> np.ndarray:
        color = (0, 0, 255) if is_alert else (255, 255, 0)
        pt1 = (int(self.p1[0]), int(self.p1[1]))
        pt2 = (int(self.p2[0]), int(self.p2[1]))
        cv2.line(frame, pt1, pt2, color, 2, cv2.LINE_AA)
        return frame
