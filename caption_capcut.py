"""Clone a CapCut project, replacing only the captions reviewed for its timeline."""
import json
import os
import shutil
import tempfile
import time
from collections import Counter
from copy import deepcopy
from difflib import SequenceMatcher
from pathlib import Path

from capcut_export import micros, read_json, uid, write_json
from capcut_parser import subtitle_text
from web_captions import caption_output_text, local_draft


def utf16_units(text):
    raw = text.encode("utf-16-le")
    return [raw[i:i+2] for i in range(0, len(raw), 2)]


def text_payload(payload, new_text):
    content = json.loads(payload) if isinstance(payload, str) else deepcopy(payload)
    if not isinstance(content, dict) or not isinstance(content.get("text"), str):
        raise ValueError("캡컷 자막 서식을 읽을 수 없습니다.")
    old = utf16_units(content["text"])
    new = utf16_units(new_text)
    transitions = SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
    mapping = {0: 0, len(old): len(new)}
    for _, a, b, c, d in transitions:
        for position in range(a, b+1):
            mapping.setdefault(position, c + round((position-a)*(d-c)/max(1,b-a)))
    for style in content.get("styles", []):
        span = style.get("range")
        if isinstance(span, list) and len(span) == 2 and all(edge in mapping for edge in span):
            style["range"] = [mapping[edge] for edge in span]
    content["text"] = new_text
    return json.dumps(content, ensure_ascii=False, separators=(",", ":")) if isinstance(payload,str) else content


def key_for(segment, material):
    timing = segment["target_timerange"]
    return timing["start"], timing["duration"], subtitle_text(material).strip()


def reviewed_captions(document, fixes):
    if document.get("origin") != "capcut":
        raise ValueError("캡컷에서 자동 자막을 생성하고 저장한 뒤 캡션 검토를 다시 열어 주세요.")
    desired = {}
    for cue in document["cues"]:
        start = micros(cue["start"])
        key = start, micros(cue["end"])-start, cue["text"]
        if key in desired:
            raise ValueError("같은 시각과 문구의 자막이 중복되어 자동으로 교체할 수 없습니다.")
        desired[key] = caption_output_text(cue, fixes.get(cue["id"]))
    for cue in document.get("excluded_game_captions", []):
        start = micros(cue["start"])
        key = start, micros(cue["end"])-start, cue["text"]
        if key in desired:
            raise ValueError("같은 시각과 문구의 자막이 중복되어 자동으로 교체할 수 없습니다.")
        desired[key] = ""
    return desired


def replace_captions(source, desired):
    draft = deepcopy(source)
    materials = draft["materials"]["texts"]
    subtitles = {row["id"]: row for row in materials if row.get("type") == "subtitle"}
    observed = Counter(key_for(segment, subtitles[segment["material_id"]])
                       for track in draft["tracks"] if track["type"] == "text"
                       for segment in track["segments"] if segment["material_id"] in subtitles)
    if observed != Counter(desired.keys()):
        raise ValueError("캡컷 자막이 검토한 버전과 다릅니다. 캡션 검토를 다시 열어 주세요.")
    usage = Counter(segment["material_id"] for track in draft["tracks"] for segment in track["segments"])
    removed_materials, changed, removed = set(), 0, 0
    for track in draft["tracks"]:
        if track["type"] != "text":
            continue
        kept = []
        for segment in track["segments"]:
            material_id = segment["material_id"]
            material = subtitles.get(material_id)
            if material is None:
                kept.append(segment)
                continue
            key = key_for(segment, material)
            replacement = desired[key]
            if not replacement.strip():
                removed_materials.add(material_id)
                removed += 1
                continue
            if replacement != key[2]:
                if usage[material_id] > 1:
                    removed_materials.add(material_id)
                    material = deepcopy(material)
                    material["id"] = uid()
                    segment["material_id"] = material["id"]
                    materials.append(material)
                for field in ("content", "base_content"):
                    if material.get(field):
                        material[field] = text_payload(material[field], replacement)
                material["recognize_text"] = replacement
                for field in ("words", "current_words"):
                    if field in material:
                        material[field] = {"start_time": [], "end_time": [], "text": []}
                if "subtitle_keywords" in material:
                    material["subtitle_keywords"] = {"range": []}
                changed += 1
            kept.append(segment)
        track["segments"] = kept
    used = {segment["material_id"] for track in draft["tracks"] for segment in track["segments"]}
    draft["materials"]["texts"] = [row for row in materials
                                  if row["id"] not in removed_materials or row["id"] in used]
    return draft, changed, removed


def remap(value, mapping):
    if isinstance(value, dict):
        return {remap(key, mapping): remap(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        return [remap(item, mapping) for item in value]
    if isinstance(value, str):
        if value in mapping:
            return mapping[value]
        for original, replacement in mapping.items():
            if original.startswith("/") and (value.startswith(original + "/") or "file://" + original + "/" in value):
                return value.replace(original, replacement, 1)
    return value


def stage_copy(staging, source, draft, destination, old_timeline, timeline_config, meta,
               timeline_id, project_id, draft_id, now):
    shutil.copytree(source, staging, symlinks=True,
                    ignore=shutil.ignore_patterns(".locked", ".DS_Store"))
    directory = staging / "Timelines"
    original_subdir = directory / old_timeline
    renamed = directory / timeline_id
    original_subdir.rename(renamed)
    mapping = {str(source): str(destination), old_timeline: timeline_id,
               timeline_config["id"]: project_id, meta["draft_id"]: draft_id}
    original_setting_files = ("draft_info.json", "draft_info.json.bak", "template-2.tmp")
    updated = remap(draft, mapping)
    updated.update(id=timeline_id, create_time=now, update_time=now)
    for folder in (staging, renamed):
        for name in original_setting_files:
            output = folder / name
            if name == "draft_info.json" or output.is_file():
                write_json(output, updated)
    settings = remap(timeline_config, mapping)
    settings.update(create_time=now, update_time=now)
    settings["timelines"][0].update(create_time=now, update_time=now)
    for name in ("project.json", "project.json.bak"):
        write_json(directory/name, settings)
    meta = remap(meta,mapping)
    meta.update(draft_id=draft_id, draft_name=destination.name, draft_fold_path=str(destination),
                draft_root_path=str(destination.parent), tm_draft_create=now, tm_draft_modified=now)
    write_json(staging/"draft_meta_info.json",meta)
    processed = {staging/"draft_info.json", renamed/"draft_info.json", staging/"draft_meta_info.json",
                 directory/"project.json"}
    tokens = tuple(item.encode() for item in mapping)
    for path in staging.rglob("*.json"):
        if path in processed or path.is_symlink() or not path.is_file():
            continue
        raw = path.read_bytes()
        if not any(token in raw for token in tokens):
            continue
        try:
            value = json.loads(raw)
        except (UnicodeError, ValueError):
            continue
        result = remap(value,mapping)
        if result != value:
            write_json(path,result)


def export_reviewed_captions(project, destination_root=None):
    draft_path = local_draft(project)
    if draft_path is None:
        raise ValueError("캡컷에서 자막을 저장한 프로젝트를 먼저 연결해 주세요.")
    source = draft_path.resolve().parent
    root = destination_root or source.parent
    registry_path = root/"root_meta_info.json"
    before = registry_path.read_bytes()
    registry = json.loads(before)
    entries = registry["all_draft_store"]
    entry = next((row for row in entries if Path(row["draft_fold_path"]).resolve() == source), None)
    if entry is None:
        raise ValueError("캡컷 로컬 목록에 원본 프로젝트가 없습니다.")
    meta = read_json(source/"draft_meta_info.json")
    timeline_config = read_json(source/"Timelines/project.json")
    snapshot = draft_path.read_bytes()
    original = json.loads(snapshot)
    old_timeline = timeline_config["main_timeline_id"]
    editable = [source/folder/name for folder in ("", f"Timelines/{old_timeline}", "Timelines")
                for name in ("draft_info.json", "draft_info.json.bak", "template-2.tmp",
                             "draft_meta_info.json", "project.json", "project.json.bak")]
    if any(path.is_symlink() for path in editable) or (source/"Timelines").is_symlink() or (
        source/"Timelines"/old_timeline).is_symlink():
        raise ValueError("링크로 연결된 캡컷 타임라인 파일은 복제할 수 없습니다.")
    if (len(timeline_config["timelines"]) != 1 or original["id"] != old_timeline
            or not (source/"Timelines"/old_timeline).is_dir()):
        raise ValueError("메인 타임라인이 하나인 캡컷 프로젝트만 자막 복제를 지원합니다.")
    native = source/"Timelines"/old_timeline/"draft_info.json"
    if native.is_file() and read_json(native) != original:
        raise ValueError("캡컷의 저장이 끝난 뒤 캡션 검토를 다시 열어 주세요.")
    review = read_json(project.report_path.with_name("caption-review.json"))
    fixes_path = project.report_path.with_name("caption-fixes.json")
    fixes = read_json(fixes_path) if fixes_path.is_file() else {}
    desired = reviewed_captions(review, fixes)
    draft, changed, removed = replace_captions(original, desired)
    if not changed and not removed:
        raise ValueError("새 프로젝트에 반영할 수정 또는 제외 자막이 없습니다.")

    draft_id, timeline_id, project_id = uid(), uid(), uid()
    now = time.time_ns()//1000
    name = f"{source.name} 자막 적용 {time.strftime('%y%m%d-%H%M%S')}-{draft_id[:4]}"
    target = root/name
    with tempfile.TemporaryDirectory(prefix=".auto-cut-captions-", dir=root) as temporary:
        staging = Path(temporary)/"project"
        stage_copy(staging,source,draft,target,old_timeline,timeline_config,meta,timeline_id,project_id,draft_id,now)
        updated_entry = dict(entry, draft_id=draft_id, draft_name=name, draft_fold_path=str(target),
                             draft_root_path=str(root), tm_draft_create=now, tm_draft_modified=now,
                             draft_json_file=str(target/"draft_info.json"), draft_cover=str(target/"draft_cover.jpg"))
        entries.insert(0,updated_entry)
        registry["draft_ids"] = max(registry["draft_ids"]+1,len(entries))
        updated_registry = Path(temporary)/"root_meta_info.json"
        write_json(updated_registry,registry)
        if registry_path.read_bytes() != before or draft_path.read_bytes() != snapshot:
            raise ValueError("캡컷 프로젝트나 목록이 변경됐습니다. 다시 시도해 주세요.")
        staging.rename(target)
        try:
            os.replace(updated_registry,registry_path)
        except OSError:
            target.rename(staging)
            raise
    return {"name":name, "folder":str(target), "source":str(source), "changed":changed, "removed":removed,
            "captions":len(desired)-removed, "duration_seconds":original["duration"]/1e6}
