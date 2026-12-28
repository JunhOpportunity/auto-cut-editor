"""Recognize Korean Overwatch UI with local Apple Vision OCR."""

import json
import math
import re
import struct
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from config import LOSS_TEMPLATE, LOSS_TEMPLATE_MIN_CORRELATION, ROI

ROOT = Path(__file__).resolve().parent
OCR_BINARY = ROOT / ".build" / "vision_ocr"
OCR_REGIONS = ("banner", "rank", "rank_progress", "queue", "hero", "health", "warmup", "subtitle")


@dataclass(frozen=True)
class Detection:
    state: str = "UNKNOWN"
    result: str | None = None
    color_confirmed: bool = False


def setup_vision():
    folder = OCR_BINARY.parent
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        binary = Path(temp) / OCR_BINARY.name
        subprocess.run(
            ["swiftc", "-O", "-module-cache-path", str(folder / "module-cache"),
             str(ROOT / "vision_ocr.swift"), "-o", str(binary)],
            check=True,
        )
        subprocess.run([str(binary), "--check"], check=True, stdout=subprocess.DEVNULL)
        binary.replace(OCR_BINARY)


class VisionOCR:
    def __init__(self, regions):
        self.regions = regions

    def __enter__(self):
        if not OCR_BINARY.is_file():
            raise ValueError("OCR 실행 파일이 없습니다. python3 main.py setup을 먼저 실행하세요.")
        self.process = subprocess.Popen(
            [str(OCR_BINARY), json.dumps(self.regions)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        return self

    def __exit__(self, *_):
        if self.process.poll() is None:
            with suppress(ProcessLookupError):
                self.process.terminate()
        self.process.communicate()

    def recognize(self, frame: bytes):
        self.process.stdin.write(struct.pack(">I", len(frame)))
        self.process.stdin.write(frame)
        self.process.stdin.flush()
        response = self.process.stdout.readline()
        if not response:
            raise ValueError("Vision OCR 프로세스가 응답 없이 종료됐습니다.")
        return json.loads(response)


class ScreenDetector(VisionOCR):
    def __init__(self):
        super().__init__({name: ROI[name] for name in OCR_REGIONS})

    def detect(self, frame: bytes):
        lines = self.recognize(frame)
        return classify(lines, frame), lines


def compact(text):
    return re.sub(r"[^0-9a-z가-힣]", "", text.casefold())


def classify(lines, frame):
    texts = {
        region: "".join(compact(line["text"]) for line in entries)
        for region, entries in lines.items()
    }
    rank = texts.get("rank", "")
    if "경쟁전" in rank or "등급진척도" in texts.get("rank_progress", ""):
        for word, result in (("승리", "win"), ("패배", "loss"), ("무승부", "draw")):
            if word in rank:
                confirmed = color_fraction(frame, ROI["rank_progress"], result, rank=True) > 0.01
                return Detection("RANK_RESULT", result, confirmed)

    # The search timer moves to the upper left during queue activities.
    if "경쟁전역할고정" in texts.get("warmup", ""):
        return Detection("WARMUP")

    for line in lines.get("banner", []):
        text = compact(line["text"])
        box = line["box"]
        if box[3] - box[1] < 0.045:
            continue
        for words, result in (
            (("승리",), "win"), (("패배",), "loss"), (("무승부",), "draw"),
            (("경기취소", "경기가취소되었습니다"), "cancelled"),
        ):
            if text in words:
                confirmed = color_fraction(frame, box, result) > 0.015
                return Detection("CANCELLED" if result == "cancelled" else "BANNER", result, confirmed)

    if is_loss_template(frame):
        return Detection("BANNER", "loss", True)

    for line in lines.get("subtitle", []):
        if re.fullmatch(r"1?아테[나니]패배", compact(line["text"])):
            return Detection("ANNOUNCER_SUBTITLE", "loss")

    hero = texts.get("hero", "")
    if any(phrase in hero for phrase in ("팀구성까지", "영웅선택", "준비까지")):
        return Detection("HERO_SELECT")
    queue = texts.get("queue", "")
    if any(phrase in queue for phrase in ("검색중", "대기시간", "게임검색")):
        return Detection("QUEUE")
    for line in lines.get("health", []):
        candidates = re.findall(r"(?<!\d)(\d{1,4})\s*(?:[/|I]\s*|\s+)(\d{3,4})(?!\d)", line["text"])
        if any(0 < int(current) <= int(total) <= 1500 and int(total) >= 100
               for current, total in candidates):
            return Detection("PLAYING")
    return Detection()


def color_fraction(frame, box, result, rank=False):
    if result not in ("win", "loss"):
        return 0.0
    offset = struct.unpack_from("<I", frame, 10)[0]
    width, height = struct.unpack_from("<ii", frame, 18)
    stride = (width * 3 + 3) & ~3
    left, top, right, bottom = [max(0.0, min(1.0, value)) for value in box]
    matching = total = 0
    for y in range(int(top * abs(height)), int(bottom * abs(height)), 3):
        row = abs(height) - y - 1 if height > 0 else y
        for x in range(int(left * width), int(right * width), 3):
            index = offset + row * stride + x * 3
            blue, green, red = frame[index:index + 3]
            if result == "win" and rank:
                match = green > 130 and green > red * 1.3 and green > blue * 1.2
            elif result == "win":
                match = red > 170 and green > 130 and red + 15 >= green and green > blue + 25
            else:
                match = red > 155 and red > green * 1.35 and red > blue * 1.25
            matching += match
            total += 1
    return matching / total if total else 0.0


def loss_signature(frame):
    """Sample the red banner's glyph contrast, removing the background by row."""
    offset = struct.unpack_from("<I", frame, 10)[0]
    width, height = struct.unpack_from("<ii", frame, 18)
    stride = (width * 3 + 3) & ~3
    size = abs(height)
    values = []
    red_pixels = 0
    for y in range(10):
        row = []
        for x in range(34):
            px = int(width * (0.31 + (x + 0.5) * 0.36 / 34))
            py = int(size * (0.32 + (y + 0.5) * 0.27 / 10))
            line = size - py - 1 if height > 0 else py
            i = offset + line * stride + px * 3
            blue, green, red = frame[i:i + 3]
            red_pixels += red > 65 and red > max(green, blue) * 2.4
            row.append(red)
        mean = sum(row) / len(row)
        values.extend(red - mean for red in row)
    return values, red_pixels / len(values)

def is_loss_template(frame):
    values, red_coverage = loss_signature(frame)
    if red_coverage < 0.55:
        return False
    similarity = sum(sample * template for sample, template in zip(values, LOSS_TEMPLATE))
    scale = math.sqrt(sum(value ** 2 for value in values) * sum(value ** 2 for value in LOSS_TEMPLATE))
    return bool(scale and similarity / scale >= LOSS_TEMPLATE_MIN_CORRELATION)
