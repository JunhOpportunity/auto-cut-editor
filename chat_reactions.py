"""Detect newly appearing Korean reaction text and rank nearby review cues."""

from collections import deque
from difflib import SequenceMatcher
import re
import unicodedata

from capcut_parser import merge_intervals
from highlight_candidates import intersection, interval_seconds
from screen_detector import VisionOCR
from video_reader import frames

CHAT_FPS = 2
CHAT_RULE_VERSION = 1
CHAT_ROI = (.76, .22, .998, .64)
PRIORITY_SECONDS = 2.5
CHAT_LEAD_SECONDS = 2.5
LAUGH = re.compile(r"ㅋ{3,}|ㅎ{4,}")
WOW = re.compile(r"(?<![가-힣A-Za-z0-9])(?:우?와{1,}|와우|헉|대박)(?![가-힣A-Za-z0-9])")


def label_chat(text):
    if LAUGH.search(text):
        return "chat_laughter"
    if WOW.search(text):
        return "chat_exclamation"
    return None


def key_for_text(text):
    normalized = unicodedata.normalize("NFC", text).casefold()
    cleaned = re.sub(r"[^a-z0-9가-힣ㄱ-ㅎㅏ-ㅣ]", "", normalized)
    return re.sub(r"(ㅋ)\1{2,}|(ㅎ)\2{3,}", lambda m: m[0][0] * 3, cleaned)


def similar(left, right):
    return left == right or (
        min(len(left), len(right)) >= 7 and SequenceMatcher(None, left, right, autojunk=False).ratio() >= 0.82
    )


def find_new_chat(readings):
    memory = deque()
    pending = []
    events = []
    for index, (timestamp, lines) in enumerate(readings):
        while memory and timestamp - memory[0][0] > 14:
            memory.popleft()
        fresh = []
        for raw in lines:
            label = label_chat(raw)
            key = key_for_text(raw) if label else ""
            if not key:
                continue
            if index < 2 or any(similar(key, known) for _, known in memory):
                # Refresh when the same text is still on screen.
                if not any(known == key and time == timestamp for time, known in memory):
                    memory.append((timestamp, key))
                continue
            candidate = next((p for p in pending if similar(key, p[0])), None)
            if candidate is not None:
                # Two consecutive frames reject transient OCR or HUD clutter.
                events.append({"time": round(candidate[1], 6), "evidence": label})
                memory.append((timestamp, key))
            elif not any(similar(key, p[0]) for p in fresh):
                fresh.append((key, timestamp))
        pending = fresh
    return events


def chat_windows(plan, visual_windows):
    # Provide lead-in frames to seed messages already visible at each window.
    return intersection(plan["scope"], merge_intervals(
        (start - CHAT_LEAD_SECONDS, end + PRIORITY_SECONDS) for start, end in visual_windows
    ))


def validate_chat_roi(roi):
    left, top, right, bottom = roi
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("채팅 영역은 0~1 사이의 왼쪽·위·오른쪽·아래 좌표가 필요합니다.")


def scan_chat(video, plan, visual_windows, roi=CHAT_ROI):
    validate_chat_roi(roi)
    windows = chat_windows(plan, visual_windows)
    events = []
    samples = 0
    if windows:
        with VisionOCR({"chat": roi}) as ocr:
            def samples_for_chat(sampled):
                nonlocal samples
                for time, image in sampled:
                    samples += 1
                    yield time, [row["text"] for row in ocr.recognize(image)["chat"]]
            for start, end in windows:
                with frames(video, CHAT_FPS, start, end) as sampled:
                    events.extend(find_new_chat(samples_for_chat(sampled)))
    return {
        "roi": list(roi), "sample_fps": CHAT_FPS, "sample_count": samples,
        "scanned_seconds": interval_seconds(windows), "events": events,
    }


def prioritize_review(chat, cues):
    matched = []
    for cue in sorted(cues, key=lambda item: (item["start_seconds"], item["end_seconds"])):
        start, end = cue["start_seconds"], cue["end_seconds"]
        messages = [msg for msg in chat
                    if start - PRIORITY_SECONDS <= msg["time"] <= end + PRIORITY_SECONDS]
        if not messages:
            continue
        if matched and start <= matched[-1]["end_seconds"] + 0.25:
            entry = matched[-1]
            entry["end_seconds"] = max(end, entry["end_seconds"])
        else:
            entry = {"start_seconds": start, "end_seconds": end, "priority": "high",
                     "signs": [], "chat_events": []}
            matched.append(entry)
        if cue["evidence"] not in entry["signs"]:
            entry["signs"].append(cue["evidence"])
        entry["chat_events"].extend(msg for msg in messages if msg not in entry["chat_events"])
    return matched
