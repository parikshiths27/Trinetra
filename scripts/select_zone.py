"""Select a polygon on a decoded video frame; no inference or model loading."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trinetra.zones.configuration import make_profile, validate_polygon


class ZoneSelection:
    """Clicks are mapped from the preview to original decoded-frame pixels."""
    def __init__(self, resolution, preview_size):
        self.width, self.height = resolution
        self.preview_width, self.preview_height = preview_size
        self.points = []

    def click(self, event, x, y, flags=None, param=None):
        if event == cv2.EVENT_RBUTTONDOWN:
            self.undo()
        elif event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 64:
            if 0 <= x < self.preview_width and 0 <= y < self.preview_height:
                self.points.append((x * (self.width-1) / (self.preview_width-1),
                                    y * (self.height-1) / (self.preview_height-1)))

    def undo(self):
        if self.points:
            self.points.pop()

    def draw(self, preview):
        output = preview.copy()
        points = [(round(x*(self.preview_width-1)/(self.width-1)),
                   round(y*(self.preview_height-1)/(self.height-1))) for x, y in self.points]
        if len(points) > 1:
            cv2.polylines(output, [np.array(points, dtype=np.int32)], len(points) > 2, (0, 255, 255), 2)
        for i, point in enumerate(points):
            cv2.circle(output, point, 4, (0, 255, 255), -1)
            cv2.putText(output, str(i+1), point, cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1)
        return output


def representative_frame(source, frame_index):
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video")
        if frame_index:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
                raise ValueError("Decoder cannot seek to the requested frame")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("Cannot decode requested frame")
        return frame
    finally:
        cap.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Local representative video")
    parser.add_argument("--output", required=True, help="New JSON profile path (never overwritten)")
    parser.add_argument("--frame", type=int, default=0, help="Zero-based representative frame index")
    parser.add_argument("--camera-id", help="Bind to this fixed camera/view instead of this exact video")
    parser.add_argument("--camera-fixed", action="store_true", help="Acknowledge fixed view with no camera motion")
    args = parser.parse_args(argv)
    if not args.camera_fixed:
        parser.error("--camera-fixed required; moving-camera footage should use detection-only")
    if args.frame < 0 or not Path(args.source).is_file():
        parser.error("Provide a local video and a nonnegative frame index")
    if Path(args.output).exists():
        parser.error("Output already exists; choose a new profile name")
    try:
        frame = representative_frame(args.source, args.frame)
        height, width = frame.shape[:2]
        scale = min(1, 1280/width, 720/height)
        size = (max(2, round(width*scale)), max(2, round(height*scale)))
        selection = ZoneSelection((width, height), size)
        preview = cv2.resize(frame, size)
        title = "TRINETRA: click vertices | right-click/U undo | R reset | S save | Q/Esc cancel"
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(title, selection.click)
        print("Select the restricted ground area. A physical fence does not calibrate a virtual zone.")
        print("S saves; U/right-click undoes; R resets; Q/Esc cancels. Stop/reselect after any view change.")
        while True:
            cv2.imshow(title, selection.draw(preview))
            key = cv2.waitKey(30) & 0xff
            if key in (27, ord('q')) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return 0
            if key == ord('u'):
                selection.undo()
            elif key == ord('r'):
                selection.points.clear()
            elif key == ord('s'):
                try:
                    validate_polygon(selection.points, width-1, height-1)
                except ValueError as exc:
                    print(f"Cannot save: {exc}")
                    continue
                profile = make_profile(args.source, (width, height), selection.points, args.camera_id, args.frame)
                output = Path(args.output)
                output.parent.mkdir(parents=True, exist_ok=True)
                with output.open("x", encoding="utf-8") as stream:
                    json.dump(profile, stream, indent=2)
                    stream.write("\n")
                print(f"Saved {output}")
                return 0
    except (ValueError, OSError, cv2.error) as exc:
        parser.exit(1, f"Zone selection failed: {exc}\nUse an existing GUI-enabled OpenCV interpreter for this tool.\n")
    finally:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


if __name__ == "__main__":
    sys.exit(main())
