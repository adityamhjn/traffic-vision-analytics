"""YOLO11 + ByteTrack vehicle analytics with annotated video and CSV outputs."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from crossing import CrossingCounter

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--line", type=float, nargs=4, default=(0.00, 0.63, 1.00, 0.36),
                        metavar=("X1", "Y1", "X2", "Y2"), help="normalized endpoint coordinates")
    parser.add_argument("--tolerance", type=float, default=12.0)
    parser.add_argument("--pixel-tolerance", action="store_true",
                        help="use actual perpendicular pixel distance (rather than raw cross product)")
    parser.add_argument("--show", action="store_true", help="display the annotated video; press q to stop")
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1 or args.tolerance < 0:
        parser.error("confidence must be in [0,1] and tolerance nonnegative")
    if any(not 0 <= v <= 1 for v in args.line) or args.line[:2] == args.line[2:]:
        parser.error("line coordinates must be in [0,1], with distinct endpoints")
    return args


def run(args):
    # Deferred imports make the geometry module and tests independently runnable.
    import cv2
    from ultralytics import YOLO

    if not args.video.is_file():
        raise FileNotFoundError(args.video)
    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    cap = cv2.VideoCapture(str(args.video))
    writer = None
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open input video")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or width <= 0 or height <= 0:
            raise RuntimeError("Invalid video properties")
        x1, y1, x2, y2 = args.line
        start, end = (int(x1 * width), int(y1 * height)), (int(x2 * width), int(y2 * height))
        if start == end:
            raise ValueError("line endpoints collapse at this resolution")
        counter = CrossingCounter(start, end, args.tolerance, args.pixel_tolerance)
        writer = cv2.VideoWriter(str(args.output / "annotated.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("Could not create output video")
        frame_num = 0
        speeds, timings, unique_ids = [], [], set()
        detection_totals, crossing_totals = Counter(), Counter()
        wall_start = perf_counter()
        with (args.output / "tracking_metrics.csv").open("w", newline="", encoding="utf-8") as df, \
             (args.output / "directional_crossings.csv").open("w", newline="", encoding="utf-8") as cf:
            detections, crossings = csv.writer(df), csv.writer(cf)
            detections.writerow(["frame", "elapsed_seconds", "model_tracking_fps", "vehicle_class",
                                 "track_id", "x1", "y1", "x2", "y2"])
            crossings.writerow(["frame", "time_seconds", "track_id", "vehicle_class",
                                "direction", "center_x", "center_y"])
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_num += 1
                t0 = perf_counter()
                result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                     classes=list(VEHICLE_CLASSES), conf=args.confidence, verbose=False)[0]
                duration = max(perf_counter() - t0, 1e-9)
                timings.append(duration)
                speeds.append(1 / duration)
                cv2.line(frame, start, end, (0, 223, 255), 3)
                boxes = result.boxes
                if boxes is not None and len(boxes):
                    coords = boxes.xyxy.cpu().numpy()
                    names = boxes.cls.int().cpu().tolist()
                    ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(coords)
                    for coords_i, cls, track_id in zip(coords, names, ids):
                        name = VEHICLE_CLASSES.get(cls, str(cls))
                        a, b, c, d = map(int, coords_i)
                        cx, cy = (a+c)//2, (b+d)//2
                        detection_totals[name] += 1
                        detections.writerow([frame_num, round((frame_num-1)/fps, 3), round(1/duration, 2),
                                             name, track_id, a, b, c, d])
                        if track_id is not None:
                            unique_ids.add(track_id)
                            if counter.update(track_id, (cx, cy)):
                                crossing_totals[name] += 1
                                crossings.writerow([frame_num, round((frame_num-1)/fps, 3),
                                                    track_id, name, "negative_to_positive", cx, cy])
                        color = (0, 200, 0) if track_id in counter.counted_ids else (0, 0, 255)
                        cv2.rectangle(frame, (a,b), (c,d), color, 2)
                        cv2.circle(frame, (cx,cy), 3, (255,0,0), -1)
                        cv2.putText(frame, f"{name} ID:{track_id}", (a, max(20,b-6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2)
                cv2.putText(frame, f"Directional count: {sum(crossing_totals.values())}", (10,30),
                            cv2.FONT_HERSHEY_SIMPLEX, .8, (255,255,255), 2)
                writer.write(frame)
                if args.show:
                    cv2.imshow("Traffic Analytics", frame)
                    if cv2.waitKey(1) & 0xff == ord("q"):
                        break
        wall_seconds = max(perf_counter() - wall_start, 1e-9)
        summary = {"frames": frame_num, "detection_records": sum(detection_totals.values()),
                   "unique_tracker_ids": len(unique_ids), "directional_crossings": sum(crossing_totals.values()),
                   "detections_by_class": dict(detection_totals), "crossings_by_class": dict(crossing_totals),
                   "mean_per_frame_model_fps": round(mean(speeds), 2) if speeds else 0,
                   "median_per_frame_model_fps": round(median(speeds), 2) if speeds else 0,
                   "aggregate_model_fps": round(frame_num/sum(timings), 2) if timings else 0,
                   "end_to_end_fps": round(frame_num/wall_seconds, 2)}
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    run(parse_args())
