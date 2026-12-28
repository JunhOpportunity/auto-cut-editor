"""Write a new single-track CapCut draft from reviewed source intervals."""

import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from copy import deepcopy
from pathlib import Path

from capcut_parser import merge_intervals
from cut_gaps import subtract_intervals
from highlight_candidates import intersection


def uid():
    return str(uuid.uuid4()).upper()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def micros(seconds):
    return round(seconds * 1_000_000)


def edit_intervals(items, decisions, duration):
    from review_labels import chosen_ranges

    cuts = []
    keeps = []
    for item in items:
        decision = decisions.get(item["id"])
        if decision:
            kept, removed = chosen_ranges(item, decision)
            keeps.extend([micros(start), micros(end)] for start, end in kept)
            cuts.extend([micros(start), micros(end)] for start, end in removed)
        elif item["group"] == "exclude":
            cuts.append([micros(item["start"]), micros(item["end"])])
    # Until explicitly reviewed, exclusion candidates remain cut.
    removed = subtract_intervals(merge_intervals(cuts), merge_intervals(keeps))
    return subtract_intervals([[0, micros(duration)]], removed)


# Draft fields for a plain clip with native audio. New IDs keep references local.
CLIP_MATERIALS = {
    "canvases", "speeds", "placeholder_infos", "sound_channel_mappings",
    "material_colors", "material_animations", "vocal_separations",
}


def build_draft(template, media, video, intervals, timeline_id, now):
    materials = template["materials"]
    source = next((item for item in materials["videos"]
                   if item.get("local_material_id") == media["id"]
                   and Path(item.get("path", "")).resolve() == video), None)
    if source is None:
        source = next((item for item in materials["videos"]
                       if Path(item.get("path", "")).resolve() == video), None)
    if source is None:
        raise ValueError("캡컷 템플릿에서 원본 영상 소재를 찾을 수 없습니다.")
    track, segment = next(((track, segment) for track in template["tracks"] if track["type"] == "video"
                           for segment in track["segments"] if segment["material_id"] == source["id"]),
                          (None, None))
    if segment is None:
        raise ValueError("캡컷 템플릿에서 원본 영상 클립을 찾을 수 없습니다.")
    if intervals and intervals[-1][1] > media["duration"] + 100_000:
        raise ValueError("분석 결과와 캡컷 원본 소재의 길이가 다릅니다.")

    new_materials = {kind: [] for kind in materials}
    clean_source = deepcopy(source)
    clean_source.update(id=uid(), duration=max(source["duration"], intervals[-1][1]),
                        path=str(video), media_path="", local_material_id=media["id"],
                        audio_fade=None, has_sound_separated=False, freeze=None)
    new_materials["videos"].append(clean_source)
    refs = [(kind, row) for kind in CLIP_MATERIALS for row in materials.get(kind, [])
            if row["id"] in segment["extra_material_refs"]]
    if any(kind == "speeds" and row["speed"] != 1 for kind, row in refs):
        raise ValueError("배속이 적용된 템플릿 클립은 1차 컷 내보내기에 사용할 수 없습니다.")

    timeline_end = 0
    segments = []
    for start, end in intervals:
        duration = end - start
        extra = []
        for kind, row in refs:
            local = deepcopy(row)
            local["id"] = uid()
            new_materials[kind].append(local)
            extra.append(local["id"])
        clip = deepcopy(segment)
        clip.update(id=uid(), material_id=clean_source["id"], extra_material_refs=extra,
                    source_timerange={"start": start, "duration": duration},
                    target_timerange={"start": timeline_end, "duration": duration},
                    speed=1.0, reverse=False, volume=1.0, last_nonzero_volume=1.0,
                    clip={"scale": {"x": 1.0, "y": 1.0}, "rotation": 0.0,
                          "transform": {"x": 0.0, "y": 0.0},
                          "flip": {"vertical": False, "horizontal": False}, "alpha": 1.0},
                    uniform_scale={"on": True, "value": 1.0}, keyframe_refs=[],
                    common_keyframes=[], group_id="", template_id="", raw_segment_id="",
                    enable_lut=False, enable_adjust=False, enable_color_curves=False,
                    enable_hsl_curves=False, enable_color_wheels=False, render_index=0,
                    track_render_index=0)
        segments.append(clip)
        timeline_end += duration

    draft = deepcopy(template)
    draft.update(id=timeline_id, duration=timeline_end, name="", create_time=now, update_time=now,
                 tracks=[dict(track, id=uid(), name="", segments=segments)], materials=new_materials,
                 keyframes={kind: [] for kind in template["keyframes"]}, keyframe_graph_list=[],
                 extra_info=None, group_container=None, cover=None, retouch_cover=None,
                 relationships=[], time_marks={"id": uid(), "mark_items": []})
    draft["config"].update(subtitle_recognition_id="", subtitle_taskinfo=[],
                           lyrics_recognition_id="", lyrics_taskinfo=[], attachment_info=[],
                           export_range=None, video_mute=False)
    return draft


def write_timeline_files(staging, template_dir, draft, timeline_id, now):
    timeline = staging / "Timelines" / timeline_id
    timeline.mkdir(parents=True)
    for directory in (staging, timeline):
        for name in ("draft_info.json", "draft_info.json.bak", "template-2.tmp"):
            write_json(directory / name, draft)
    project = read_json(template_dir / "Timelines/project.json")
    project.update(id=uid(), main_timeline_id=timeline_id, create_time=now, update_time=now)
    project["timelines"] = [{"create_time": now, "update_time": now, "id": timeline_id,
                             "name": "타임라인 01", "is_marked_delete": False}]
    for name in ("project.json", "project.json.bak"):
        write_json(timeline.parent / name, project)
    layout = read_json(template_dir / "timeline_layout.json")
    layout["dockItems"] = [{"dockIndex": 0, "ratio": 1, "timelineIds": [timeline_id],
                           "timelineNames": ["타임라인 01"]}]
    write_json(staging / "timeline_layout.json", layout)


def export_capcut(project, decisions, destination_root=None):
    report = read_json(project.report_path)
    alternate = report.get("export_template")
    template_path = Path(alternate or (report.get("capcut_comparison") or {}).get("draft", ""))
    if not template_path.is_file():
        raise ValueError("이 결과에 연결된 캡컷 프로젝트가 없어 내보낼 수 없습니다.")
    template_dir = template_path.resolve().parent
    root = destination_root or template_dir.parent
    registry_path = root / "root_meta_info.json"
    if not registry_path.is_file():
        raise ValueError("캡컷 로컬 프로젝트 목록을 찾을 수 없습니다.")
    intervals = edit_intervals(project.items, decisions, project.duration)
    if not intervals:
        raise ValueError("남길 영상이 없습니다. 적어도 한 구간을 남겨주세요.")

    meta = read_json(template_dir / "draft_meta_info.json")
    meta_source = next((item for group in meta["draft_materials"] for item in group["value"]
                        if Path(item.get("file_Path", "")).resolve() == project.video), None)
    template = read_json(template_path)
    if not meta_source and alternate:
        used = {segment["material_id"] for track in template["tracks"] if track["type"] == "video"
                for segment in track["segments"] if segment.get("speed", 1) == 1}
        material = max((row for row in template["materials"]["videos"] if row["id"] in used),
                       key=lambda row: row["duration"])
        prototype = next(row for group in meta["draft_materials"] if group["type"] == 0
                         for row in group["value"] if row["id"] == material["local_material_id"])
        info = subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
                               "stream=width,height","-of","json",str(project.video)],
                              check=True, capture_output=True, text=True)
        dimensions = json.loads(info.stdout)["streams"][0]
        media_id = uid()
        meta_source = dict(prototype, id=media_id, file_Path=str(project.video), extra_info=project.video.name,
                           duration=micros(project.duration), width=dimensions["width"], height=dimensions["height"])
        material.update(path=str(project.video), local_material_id=media_id, duration=meta_source["duration"],
                        width=dimensions["width"], height=dimensions["height"], material_name=project.video.name)
        template["canvas_config"].update(width=dimensions["width"], height=dimensions["height"])
    if not meta_source:
        raise ValueError("캡컷 소재 목록에서 원본 영상을 찾을 수 없습니다.")
    now = time.time_ns() // 1_000
    timeline_id = uid()
    draft_id = uid()
    name = f"auto-cut {project.name} 1차 {time.strftime('%y%m%d-%H%M%S')}-{draft_id[:4]}"
    target = root / name
    draft = build_draft(template, meta_source, project.video, intervals, timeline_id, now)
    duration = draft["duration"]
    meta.update(draft_id=draft_id, draft_name=name, draft_fold_path=str(target),
                draft_root_path=str(root), tm_draft_create=now, tm_draft_modified=now,
                tm_duration=duration, draft_cover="draft_cover.jpg", draft_segment_extra_info=[],
                draft_materials_copied_info=[], draft_timeline_materials_size_=project.video.stat().st_size)
    for group in meta["draft_materials"]:
        group["value"] = [meta_source] if group["type"] == 0 else []

    with tempfile.TemporaryDirectory(prefix=".auto-cut-", dir=root) as work:
        staging = Path(work) / "draft"
        staging.mkdir()
        write_timeline_files(staging, template_dir, draft, timeline_id, now)
        write_json(staging / "draft_meta_info.json", meta)
        virtual = read_json(template_dir / "draft_virtual_store.json")
        for group in virtual["draft_virtual_store"]:
            if group["type"] == 1:
                group["value"] = [{"child_id": meta_source["id"], "parent_id": ""}]
        write_json(staging / "draft_virtual_store.json", virtual)
        for name_to_copy in ("draft_agency_config.json", "performance_opt_info.json"):
            shutil.copyfile(template_dir / name_to_copy, staging / name_to_copy)
        cover = staging / "draft_cover.jpg"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", str(intervals[0][0] / 1_000_000),
                        "-i", str(project.video), "-map", "0:v:0", "-vf", "scale=480:-2",
                        "-frames:v", "1", "-update", "1", str(cover)], check=True, capture_output=True)
        shutil.copyfile(cover, staging / "Timelines" / timeline_id / cover.name)

        before = registry_path.read_bytes()
        registry = json.loads(before)
        entries = registry["all_draft_store"]
        template_entry = next((entry for entry in entries
                               if Path(entry["draft_fold_path"]).resolve() == template_dir), None)
        if template_entry is None:
            raise ValueError("캡컷 프로젝트 목록에 원본 템플릿이 없습니다.")
        entry = dict(template_entry, draft_id=draft_id, draft_name=name, draft_fold_path=str(target),
                     draft_root_path=str(root), tm_draft_create=now, tm_draft_modified=now,
                     tm_duration=duration, draft_json_file=str(target / template_path.name),
                     draft_cover=str(target / cover.name), draft_timeline_materials_size=project.video.stat().st_size)
        entries.insert(0, entry)
        registry["draft_ids"] = max(registry["draft_ids"] + 1, len(entries))
        updated = Path(work) / "root_meta_info.json"
        write_json(updated, registry)
        if registry_path.read_bytes() != before:
            raise ValueError("캡컷 프로젝트 목록이 바뀌었습니다. 내보내기를 다시 시도하세요.")
        staging.rename(target)
        try:
            os.replace(updated, registry_path)
        except OSError:
            target.rename(staging)
            raise

    scope = [[micros(start), micros(end)] for start, end in report["scope"]]
    return {"name": name, "folder": str(target), "clips": len(intervals),
            "duration_seconds": duration / 1_000_000,
            "removed_seconds": (micros(project.duration) - duration) / 1_000_000,
            "analyzed_seconds": sum(end - start for start, end in intersection(
                [[0, micros(project.duration)]], scope)) / 1_000_000}
