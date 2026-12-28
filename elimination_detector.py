"""Find and deduplicate visible elimination notices in the Korean Overwatch HUD."""

import ctypes
import re
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from config import ELIMINATION_CROP
from screen_detector import OCR_BINARY, VisionOCR, compact

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "elimination_icon.c"
LIBRARY = ROOT / ".build" / "elimination_icon.dylib"
MAX_HITS = 12
REVIEW_HEIGHT = 376
REVIEW_REGIONS = {
    "notice": (0.02, 0.21, 0.98, 0.54),
    "replay": (0.29, 0.70, 0.71, 0.95),
}


class IconHit(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int), ("y", ctypes.c_int), ("score", ctypes.c_int),
        ("signature", ctypes.c_uint64),
    ]


def build_elimination_detector():
    if not OCR_BINARY.is_file():
        raise ValueError("OCR 실행 파일이 없습니다. python3 main.py setup을 먼저 실행하세요.")
    if LIBRARY.is_file() and LIBRARY.stat().st_mtime_ns >= SOURCE.stat().st_mtime_ns:
        return
    LIBRARY.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=LIBRARY.parent) as folder:
        binary = Path(folder) / LIBRARY.name
        subprocess.run([
            "clang", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-dynamiclib",
            str(SOURCE), "-o", str(binary),
        ], check=True)
        binary.replace(LIBRARY)


class EliminationDetector:
    def __init__(self):
        self.scan = ctypes.CDLL(str(LIBRARY)).find_elimination_icons
        self.scan.argtypes = (
            ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(IconHit),
        )
        self.scan.restype = ctypes.c_int

    def detect(self, frame):
        width, height = ELIMINATION_CROP[2:]
        if len(frame) != width * height * 3:
            raise ValueError("처치 알림 분석 프레임 크기가 올바르지 않습니다.")
        hits = (IconHit * MAX_HITS)()
        count = self.scan(frame, width, height, hits)
        return hits[:count]


@dataclass
class Notice:
    start: float
    last_seen: float
    samples: int
    icon: IconHit
    signatures: deque
    peak_time: float
    peak_score: int
    peak_icon: IconHit

    def update(self, time, icon):
        self.last_seen = time
        self.samples += 1
        self.icon = icon
        self.signatures.append(icon.signature)
        if icon.score > self.peak_score:
            self.peak_time = time
            self.peak_score = icon.score
            self.peak_icon = icon

    def distance(self, icon):
        dx = abs(self.icon.x - icon.x)
        dy = abs(self.icon.y - icon.y)
        if dx > 9 or dy > 39:
            return None
        signature = min((old ^ icon.signature).bit_count() for old in self.signatures)
        if signature > (16 if dy <= 10 else 10):
            return None
        return dx + dy / 4 + signature


class NoticeTracker:
    def __init__(self, fps):
        self.tick = 1 / fps
        self.max_gap = max(0.6, 2 * self.tick)
        self.active = []
        self.finished = []

    def observe(self, time, hits):
        recent = []
        for notice in self.active:
            if time - notice.last_seen <= self.max_gap + 1e-6:
                recent.append(notice)
            else:
                self.finished.append(notice)
        self.active = recent

        matches = []
        for i, notice in enumerate(recent):
            for j, hit in enumerate(hits):
                distance = notice.distance(hit)
                if distance is not None:
                    matches.append((distance, i, j))

        assigned_notices = set()
        assigned_hits = set()
        for _, i, j in sorted(matches):
            if i not in assigned_notices and j not in assigned_hits:
                recent[i].update(time, hits[j])
                assigned_notices.add(i)
                assigned_hits.add(j)

        for j, hit in enumerate(hits):
            if j not in assigned_hits:
                self.active.append(Notice(
                    time, time, 1, hit, deque([hit.signature], maxlen=4), time, hit.score, hit,
                ))

    def finish(self, end):
        notices = sorted(self.finished + self.active, key=lambda notice: notice.start)
        return [
            {
                "time": round(n.start, 6),
                "visible_until": round(min(end, n.last_seen + self.tick), 6),
                "peak_time": round(n.peak_time, 6),
                "sample_count": n.samples,
                "icon_x": n.peak_icon.x,
                "icon_y": n.peak_icon.y,
            }
            for n in notices if n.samples >= 2
        ]


def review_notices(video, notices, fps):
    if not notices:
        return [], 0

    x, y, width, _ = ELIMINATION_CROP
    filtered = []
    replay_count = 0
    with VisionOCR(REVIEW_REGIONS) as ocr:
        for notice in notices:
            shot = subprocess.check_output([
                "ffmpeg", "-nostdin", "-v", "error", "-ss",
                str(notice["peak_time"] + 0.25 / fps), "-i", str(video.resolve()),
                "-map", "0:v:0", "-frames:v", "1",
                "-vf", f"scale=1920:1080,crop={width}:{REVIEW_HEIGHT}:{x}:{y}",
                "-pix_fmt", "bgr24", "-threads", "1", "-c:v", "bmp", "-f", "image2pipe", "pipe:1",
            ])
            if not shot:
                raise ValueError("처치 알림 검토용 프레임을 읽을 수 없습니다.")
            lines = ocr.recognize(shot)
            kind, label = notice_text(lines, notice["icon_x"], notice["icon_y"], width)
            if kind == "replay":
                replay_count += 1
            if kind != "notice":
                continue
            clean = {key: notice[key] for key in ("time", "visible_until", "peak_time", "sample_count")}
            if label:
                clean["label"] = label
            filtered.append(clean)
    return merge_repeated_labels(filtered), replay_count


def notice_text(lines, icon_x, icon_y, width):
    replay = "".join(compact(line["text"]) for line in lines.get("replay", []))
    if re.search(r"[처쳐]치영[상삼]", replay):
        return "replay", None

    center = (icon_y + 9) / REVIEW_HEIGHT
    left = (icon_x + 25) / width
    labels = []
    for line in lines.get("notice", []):
        x1, y1, x2, y2 = line["box"]
        distance = abs((y1 + y2) / 2 - center)
        label = clean_label(line["text"])
        if distance <= 0.027 and x1 <= left + 0.05 and x2 > left and not label.isnumeric():
            if len(compact(label)) >= 2:
                labels.append((distance, label))
    label = min(labels)[1] if labels else None
    if label and re.fullmatch(r"\d+명동시[처치]{2}", compact(label)):
        return "achievement", None
    return "notice", label


def clean_label(text):
    label = re.sub(r"^[^가-힣A-Za-z0-9]+|\s+\d{1,3}$", "", text).strip()
    return re.sub(r"^(?:[A-Za-z]{1,2}|\d[%.,])\s+", "", label)


def matching_labels(left, right):
    if not left or not right:
        return False
    if left == right:
        return True
    # The same small HUD text can have one OCR substitution while it animates.
    return len(left) == len(right) >= 5 and sum(a != b for a, b in zip(left, right)) == 1


def merge_repeated_labels(notices):
    merged = []
    for notice in notices:
        label = compact(notice.get("label", ""))
        previous = next((
            candidate for candidate in reversed(merged)
            if notice["time"] <= candidate["visible_until"] + 0.600001
            and matching_labels(label, compact(candidate.get("label", "")))
        ), None)
        if previous:
            previous["visible_until"] = max(previous["visible_until"], notice["visible_until"])
            previous["sample_count"] += notice["sample_count"]
        else:
            merged.append(notice)
    return merged
