"""Read plaintext CapCut drafts and extract source and edited time ranges."""

import json
import posixpath
import unicodedata
from pathlib import Path

DRAFT_NAMES = ("draft_info.json", "draft_content.json")
MICROSECONDS = 1_000_000


def path_key(path):
    return unicodedata.normalize("NFC", posixpath.normpath(str(path).replace("\\", "/")))


def time_range(timerange):
    if not timerange:
        return None
    start = timerange["start"]
    duration = timerange["duration"]
    if start < 0 or duration < 0:
        raise ValueError("캡컷 구간의 시작/길이는 0 이상이어야 합니다.")
    return {"start": start / MICROSECONDS, "end": (start + duration) / MICROSECONDS}


def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def complement(intervals, duration):
    end = 0.0
    gaps = []
    for start, stop in intervals:
        if start > end:
            gaps.append([end, start])
        end = stop
    if end < duration:
        gaps.append([end, duration])
    return gaps


def drafts_under(path: Path):
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ValueError(f"캡컷 프로젝트 경로가 없습니다. {path}")
    projects = {}
    for name in DRAFT_NAMES:
        for draft in sorted(path.rglob(name)):
            projects.setdefault(draft.parent, draft)
    if not projects:
        raise ValueError(f"캡컷 프로젝트 JSON을 찾지 못했습니다. {path}")
    return sorted(projects.values())


def subtitle_text(material):
    content = material.get("content")
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except json.JSONDecodeError:
            return content
    if isinstance(content, dict) and "text" in content:
        return content["text"]
    return material.get("recognize_text") or ""


def parse_draft(path: Path):
    try:
        draft = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"읽을 수 있는 캡컷 JSON이 아닙니다. {path}") from error
    if not isinstance(draft, dict) or not isinstance(draft.get("tracks"), list):
        raise ValueError(f"캡컷 JSON에 tracks 배열이 없습니다. {path}")

    collections = draft.get("materials", {})
    clips = {"video": [], "text": [], "audio": []}
    sources = {}
    for kind in clips:
        materials = {material["id"]: material for material in collections.get(kind + "s", [])}
        for track_index, track in enumerate(draft["tracks"]):
            if track.get("type") != kind:
                continue
            for segment in track.get("segments", []):
                material_id = segment.get("material_id")
                material = materials.get(material_id, {})
                source_range = time_range(segment.get("source_timerange"))
                row = {
                    "segment_id": segment.get("id"),
                    "track_index": track_index,
                    "material_id": material_id,
                    "source_range": source_range,
                    "timeline_range": time_range(segment.get("target_timerange")),
                    "speed": segment.get("speed", 1),
                    "reverse": segment.get("reverse", False),
                }
                if kind == "text":
                    row["text"] = subtitle_text(material)
                else:
                    row["source_path"] = material.get("path") or material.get("media_path") or None
                if kind == "video":
                    row["transform"] = segment.get("clip")
                    if row["source_path"]:
                        key = path_key(row["source_path"])
                        source = sources.setdefault(key, {
                            "path": row["source_path"], "duration_seconds": None,
                            "clip_count": 0, "selected_intervals": [],
                        })
                        duration = material.get("duration") or 0
                        if duration > 0:
                            source["duration_seconds"] = max(source["duration_seconds"] or 0,
                                                             duration / MICROSECONDS)
                        source["clip_count"] += 1
                        if source_range:
                            source["selected_intervals"].append((source_range["start"], source_range["end"]))
                clips[kind].append(row)

        clips[kind].sort(key=lambda row: (row["timeline_range"] or {}).get("start", float("inf")))

    for source in sources.values():
        intervals = source["selected_intervals"]
        duration = source["duration_seconds"]
        if duration is not None:
            intervals = [(max(0, start), min(end, duration)) for start, end in intervals]
        source["selected_intervals"] = merge_intervals(intervals)
        source["selected_seconds"] = round(sum(end - start for start, end in source["selected_intervals"]), 6)
        source["unselected_intervals"] = complement(source["selected_intervals"], duration) if duration is not None else None

    return {
        "draft": str(path.resolve()),
        "project_id": draft.get("id"),
        "fps": draft.get("fps"),
        "duration_seconds": draft["duration"] / MICROSECONDS if "duration" in draft else None,
        "sources": list(sources.values()),
        "clips": clips["video"],
        "subtitles": clips["text"],
        "audio": clips["audio"],
    }
