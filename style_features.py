"""Local, label-independent audio and visual features on a fixed source-time grid."""

import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import statistics
import subprocess

from video_reader import video_duration

WINDOW = 5
RATE = 4000
WIDTH = 64
HEIGHT = 36
FRAME_BYTES = WIDTH * HEIGHT * 3
FEATURE_NAMES = (
    "audio_level", "audio_p20", "audio_p80", "audio_dynamic", "audio_quiet_fraction",
    "audio_peak_share", "audio_changes", "audio_zcr",
    "game_motion", "game_peak_motion", "facecam_motion", "facecam_peak_motion",
    "game_luma", "game_saturation", "red_fraction", "white_fraction",
)
GAME_PIXELS = [3 * (y * WIDTH + x) for y in range(4, 32) for x in range(2, 47)]
CAM_PIXELS = [3 * (y * WIDTH + x) for y in range(14, 34) for x in range(49, 63)]


def mean(values):
    return statistics.fmean(values) if values else 0.0


def quantile(values, fraction):
    return sorted(values)[round((len(values) - 1) * fraction)] if values else 0.0


def audio_descriptor(blocks):
    log_levels = []
    changes = []
    peaks = []
    crossings = []
    for part in blocks:
        if not part:
            continue
        level = math.sqrt(sum(n * n for n in part) / len(part)) / 32768
        log_levels.append(20 * math.log10(max(level, 0.0001)))
        peaks.append(max(abs(min(part)), abs(max(part))) / 32768)
        crossings.append(sum((a < 0) != (b < 0) for a, b in zip(part, part[1:])) / len(part))
    changes = [abs(a - b) for a, b in zip(log_levels, log_levels[1:])]
    low, high = quantile(log_levels, 0.2), quantile(log_levels, 0.8)
    return [mean(log_levels), low, high, high - low,
            mean([level < -42 for level in log_levels]), mean([peak > 0.25 for peak in peaks]),
            mean(changes), mean(crossings)]


def pcm(video, start, end):
    proc = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-i", str(video), "-t", str(end - start),
        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1",
    ], check=True, capture_output=True)
    return array("h", proc.stdout)


def frame_descriptor(frame, previous):
    colors = [(frame[i], frame[i + 1], frame[i + 2]) for i in GAME_PIXELS]
    luma = [(.2126*r + .7152*g + .0722*b) / 255 for r, g, b in colors]
    zeros = [0, 0] if previous is None else [
        mean([abs(frame[i] - previous[i]) + abs(frame[i+1] - previous[i+1]) +
              abs(frame[i+2] - previous[i+2]) for i in indexes]) / 765 for indexes in (GAME_PIXELS, CAM_PIXELS)
    ]
    return zeros + [mean(luma), mean([(max(c) - min(c)) / 255 for c in colors]),
                    mean([r > 120 and r > g * 1.5 and r > b * 1.3 for r, g, b in colors]),
                    mean([min(c) > 196 for c in colors])]


def video_descriptors(video, start, end):
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-skip_frame", "nokey", "-threads", "2",
        "-ss", str(start), "-i", str(video), "-t", str(end - start), "-map", "0:v:0", "-an",
        "-vf", f"fps=1/2:start_time=0,scale={WIDTH}:{HEIGHT}:flags=area",
        "-pix_fmt", "rgb24", "-c:v", "rawvideo", "-threads", "1", "-f", "rawvideo", "pipe:1",
    ]
    data = subprocess.run(command, check=True, capture_output=True).stdout
    if not data:
        raise ValueError(f"원본 영상 특징을 읽을 수 없습니다. {video} {start}")
    buckets = [[] for _ in range(math.ceil((end - start) / WINDOW))]
    previous = None
    for i in range(len(data) // FRAME_BYTES):
        frame = data[i * FRAME_BYTES:(i + 1) * FRAME_BYTES]
        bucket = min(i * 2 // WINDOW, len(buckets) - 1)
        buckets[bucket].append(frame_descriptor(frame, previous))
        previous = frame
    return buckets


def section(video, start, end):
    audio = pcm(video, start, end)
    visual = video_descriptors(video, start, end)
    result = []
    for i, left in enumerate(range(start, math.ceil(end), WINDOW)):
        right = min(left + WINDOW, end)
        a, b = (left - start) * RATE, round((right - start) * RATE)
        levels = audio_descriptor([audio[j:min(b, j + RATE // 4)] for j in range(a, b, RATE // 4)])
        picture = visual[i] or (visual[i-1] if i else [])
        cols = [list(col) for col in zip(*picture)] if picture else [[] for _ in range(6)]
        visual_values = [mean(cols[0]), max(cols[0], default=0), mean(cols[1]), max(cols[1], default=0)]
        visual_values += [mean(col) for col in cols[2:]]
        result.append([left, right, *[round(v, 7) for v in levels + visual_values]])
    return result


def extract(video, zones=None):
    duration = video_duration(video)
    zones = zones or [[0, duration]]
    if any(start % WINDOW or start < 0 or end <= start for start, end in zones):
        raise ValueError("특징 시작은 5초 그리드 위에 있어야 합니다.")
    chunks = [(start, min(600 + start, end, duration))
              for start0, end in zones for start in range(start0, math.ceil(min(end, duration)), 600)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(section, video, start, end) for start, end in chunks]
        rows = [row for task in tasks for row in task.result()]
    return dict(video=str(video.resolve()), duration_seconds=duration, names=FEATURE_NAMES, windows=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zones", type=json.loads)
    args = parser.parse_args()
    data = extract(args.video, args.zones)
    args.output.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(args.output, len(data["windows"]), flush=True)


if __name__ == "__main__":
    main()
