"""Find conservative facecam review cues from face and hand geometry."""

import json
import subprocess
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from capcut_parser import merge_intervals
from highlight_candidates import intersection, interval_seconds
from video_reader import frames

ROOT = Path(__file__).resolve().parent
BINARY = ROOT / ".build" / "visual_pose"
SOURCE = ROOT / "visual_pose.swift"
VISUAL_FPS = 3
VISUAL_RULE_VERSION = 3
FACECAM_CROP = (1360, 430, 560, 650)
SCAN_CONTEXT_SECONDS = 1.25
MIN_POSE_SAMPLES = 3
SURPRISE_LABEL = "visual_surprise_candidate"


def visual_windows(plan):
    padded = merge_intervals(
        (start - SCAN_CONTEXT_SECONDS, end + SCAN_CONTEXT_SECONDS)
        for start, end in plan["exclusion_candidates"]
    )
    return intersection(plan["scope"], padded)


def validate_crop(crop):
    x, y, width, height = crop
    if min(x, y) < 0 or min(width, height) < 2 or x + width > 1920 or y + height > 1080:
        raise ValueError("얼굴캠 좌표가 1920×1080 화면 범위를 벗어났습니다.")


def build_pose():
    BINARY.parent.mkdir(exist_ok=True)
    if BINARY.is_file() and BINARY.stat().st_mtime_ns >= SOURCE.stat().st_mtime_ns:
        return
    with TemporaryDirectory(dir=BINARY.parent) as temp:
        binary = Path(temp) / BINARY.name
        subprocess.run([
            "swiftc", "-O", "-module-cache-path", str(BINARY.parent / "pose-module-cache"),
            str(SOURCE), "-o", str(binary),
        ], check=True)
        binary.replace(BINARY)


@contextmanager
def poses(crop):
    build_pose()
    with subprocess.Popen(
        [str(BINARY), str(crop[2]), str(crop[3])],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as process:
        try:
            yield process
        finally:
            process.stdin.close()
        if process.wait():
            raise ValueError("Vision의 얼굴·손 자세 분석이 완료되지 않았습니다.")


def pose_signals(pose):
    if not pose["face"]:
        return set()
    active = set()
    if pose["handsCoveringMouth"] >= 1:
        active.add("visual_mouth_cover")
    if (pose.get("mouthRatio") or 0) >= 0.45 and pose["handsAtMouth"] == 0:
        active.add("visual_wide_mouth")
    return active


def surprise_signal(pose, reference):
    if not pose["face"] or pose["handsAtMouth"] or len(reference) < 3:
        return False
    metrics = ("mouthRatio", "eyeRatio", "browGap")
    if any(pose.get(key) is None for key in metrics):
        return False
    values = [[old[key] for old in reference if old.get(key) is not None] for key in metrics]
    if any(len(history) < 3 for history in values):
        return False
    mouth, eyes, brows = (pose[k] - median(history) for k, history in zip(metrics, values, strict=True))
    return pose["mouthRatio"] >= 0.26 and mouth >= 0.13 and (eyes >= 0.036 or brows >= 0.024)


def track_visual(observations, end):
    runs = {}
    result = []
    history = deque()

    def close(label):
        start, last, count = runs.pop(label)
        if count >= (2 if label == SURPRISE_LABEL else MIN_POSE_SAMPLES):
            result.append({
                "start_seconds": round(start, 6),
                "end_seconds": round(min(end, last + 1 / VISUAL_FPS), 6),
                "evidence": label, "samples": count,
            })

    for timestamp, pose in observations:
        signals = pose_signals(pose)
        while history and timestamp - history[0][0] > 2.8:
            history.popleft()
        reference = [old for time, old in history if timestamp - time >= 0.60]
        if surprise_signal(pose, reference):
            signals.add(SURPRISE_LABEL)
        if pose["face"] and not pose["handsAtMouth"] and SURPRISE_LABEL not in signals:
            history.append((timestamp, pose))
        for label in list(runs):
            if label not in signals or timestamp - runs[label][1] > 1 / VISUAL_FPS + 1e-5:
                close(label)
        for label in signals:
            if label in runs:
                start, _, count = runs[label]
                runs[label] = (start, timestamp, count + 1)
            else:
                runs[label] = (timestamp, timestamp, 1)
    for label in list(runs):
        close(label)
    return sorted(result, key=lambda row: (row["start_seconds"], row["evidence"]))


def scan_visual(video, plan, crop=FACECAM_CROP):
    validate_crop(crop)
    windows = visual_windows(plan)
    result = []
    samples = faces = 0
    if windows:
        with poses(crop) as process:
            def observations(sampled):
                nonlocal samples, faces
                for time, frame in sampled:
                    process.stdin.write(frame)
                    process.stdin.flush()
                    data = process.stdout.readline()
                    if not data:
                        raise ValueError("얼굴캠 자세 분석 프로세스가 중간에 종료됐습니다.")
                    pose = json.loads(data)
                    samples += 1
                    faces += int(pose["face"])
                    yield time, pose

            for start, end in windows:
                with frames(video, VISUAL_FPS, start, end, raw_crop=crop) as sampled:
                    result.extend(track_visual(observations(sampled), end))
    return {
        "crop": list(crop), "sample_fps": VISUAL_FPS,
        "scanned_seconds": interval_seconds(windows),
        "sample_count": samples, "face_sample_count": faces,
        "cues": result,
    }
