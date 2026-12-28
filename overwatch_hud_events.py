"""Read transient Overwatch objective and team-wipe banners."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import re

from screen_detector import VisionOCR, compact
from video_reader import frames

HUD_FPS = 2
HUD_ROI = {"banner": (0.30, 0.15, 0.70, 0.40)}
HUD_TEXT = {
    "team_wipe": re.compile(r"전원[처저]치"),
    "next_objective": re.compile(r"[다나]음(?:플래시포[인민]트|거점)"),
    "objective_engaged": re.compile(r"(?:플래시포[인민]트(?:공격|수비)|거점(?:활성화|확보))"),
}


@dataclass
class BannerRun:
    first: float
    last: float
    label: str
    samples: int = 1


def recognize_banners(lines):
    banners = {}
    for line in lines:
        left, top, right, bottom = line["box"]
        if abs((left + right) / 2 - 0.5) > 0.075 or bottom - top < 0.035:
            continue
        normalized = compact(line["text"])
        for kind, pattern in HUD_TEXT.items():
            if pattern.fullmatch(normalized):
                banners[kind] = line["text"]
    return banners


def track_banners(observations):
    runs = {}
    confirmed = []

    def close(kind, run):
        if run.samples >= 2:
            confirmed.append({
                "kind": kind, "time": round(run.first, 6),
                "last_seen": round(run.last, 6), "label": run.label,
                "source": "hud_ocr", "samples": run.samples,
            })

    for timestamp, labels in observations:
        for kind, run in list(runs.items()):
            if timestamp - run.last > 1.5:
                close(kind, run)
                del runs[kind]
        for kind, label in labels.items():
            if kind in runs:
                runs[kind].last = timestamp
                runs[kind].samples += 1
            else:
                runs[kind] = BannerRun(timestamp, timestamp, label)
    for kind, run in runs.items():
        close(kind, run)
    return sorted(confirmed, key=lambda event: (event["time"], event["kind"]))


def scan_hud(video, match):
    with VisionOCR(HUD_ROI) as ocr, frames(
        video, HUD_FPS, match["start_time"], match["end_time"]
    ) as sampled:
        return track_banners(
            (timestamp, recognize_banners(ocr.recognize(frame)["banner"]))
            for timestamp, frame in sampled
        )


def scan_match_hud(video, matches):
    if not matches:
        return {}
    with ThreadPoolExecutor(max_workers=min(5, len(matches))) as pool:
        reports = pool.map(lambda match: scan_hud(video, match), matches)
        return {match["match_id"]: events for match, events in zip(matches, reports, strict=True)}
