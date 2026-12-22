# Traffic Vision Analytics

Vehicle detection, multi-object tracking, directional line counting and structured performance reporting in Python.

**Portfolio project | Aditya Mahajan | Society of Intelligent Systems, TIET**

## Pipeline

Input video -> pretrained YOLO11n vehicle detections -> ByteTrack association -> directional crossing state -> annotated video + CSVs + summary.

The project grew out of experiments with pretrained SiamFC single-object tracking. An interactive ROI-based demo was useful for following one vehicle, but crowded, moving highway traffic called for a detector plus a multi-object association tracker. The multi-object pipeline restricts detections to cars, motorcycles, buses and trucks. Each track ID retains its last stable side of an angled counting line; only negative-to-positive transitions count, and each track ID can count once.

## Original experiment results

These figures are from the supplied original-run CSV logs, not a fresh benchmark of the refactored CLI.

| Metric | Result |
|---|---:|
| Highway frames | 660 |
| Detection records | 9,032 |
| Distinct tracker IDs | 146 |
| Mean per-frame model-tracking FPS | 48.45 |
| Median per-frame model-tracking FPS | 50.21 |
| Directional crossing events | 45 |
| Car / truck crossing events | 42 / 3 |

FPS is the reciprocal of the measured model.track duration, aggregated once per frame. It is not total video processing throughput. Tracker IDs are not guaranteed to represent distinct physical vehicles because identity switches can occur. No ground-truth annotations were provided, so no accuracy, MOTA, IDF1, or counting-error claim is made.

## Quick start

Python 3.10+; Python virtual environments are recommended.

    python -m venv .venv
    # Windows PowerShell
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python traffic_analytics.py --video path/to/your_video.mp4 --output outputs

YOLO11n weights must be available through your installed Ultralytics setup or supplied via `--model path/to/model.pt`. Use a video you are authorized to process. For a different camera view, adjust `--line X1 Y1 X2 Y2` (all normalized to 0-1). The default line comes from the original highway experiment. The default threshold preserves the original raw signed cross-product behavior; `--pixel-tolerance` instead uses perpendicular distance in pixels. Neither default is universally appropriate for a new camera.

Use `--show` for an interactive preview. Without it the CLI runs without the display window.

## Artifacts

- `outputs/annotated.mp4`: labeled vehicle tracks and total directional count.
- `outputs/tracking_metrics.csv`: per-detection coordinates, class, ID, and shared frame timing.
- `outputs/directional_crossings.csv`: unique counted tracker IDs, direction and event details.
- `outputs/summary.json`: frame count, class totals, ID count, model throughput and end-to-end FPS.

## Tests

Run geometry and state-transition tests without model dependencies:

    python -m unittest discover -s tests -v

## Limitations and future work

- Add a manually annotated test set to calculate counting error and tracker quality.
- Test on diverse viewpoints and traffic density, and document hardware and package versions.
- Track identity changes and occlusions; ID-based deduplication alone cannot eliminate all double counts.
- Calibrate the directional counting line and pixel tolerance per camera.

## Attribution and publication

The original project's single-object experiment used an existing pretrained PyTorch SiamFC implementation; it did not train or invent SiamFC. YOLO11 and ByteTrack are third-party components accessed through Ultralytics. This refactored package includes neither their source code nor model weights. The supplied SiamFC README and MIT license belong to that upstream project; they should not be treated as a license covering this entire portfolio repository.

Original videos, raw event logs and model weights are deliberately omitted pending confirmation of redistribution rights. Obtain SIS authorization, confirm the original traffic clip's provenance, and choose an appropriate license for your own code before making the repository public. Do not claim those upstream models as original work.
