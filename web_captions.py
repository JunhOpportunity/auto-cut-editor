"""Load the latest CapCut subtitles or transcribe an approved cut for review."""
import re
import subprocess
from collections import defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata

from audio_features import BUILD, DEFAULT_MODEL, extract_audio, whisper_speech
from capcut_export import edit_intervals
from capcut_parser import parse_draft, subtitle_text
from caption_review import WORD, words
from caption_feedback import learned_suggestions
from style_model import read, write

ROOT = Path(__file__).resolve().parent

# Narrow, recognizable Overwatch callouts and recurrent transcription variants.
GAME_CALLOUT = re.compile(r"|".join((
    r"발굴\s*(?:개시|배신|대신)",
    r"(?:적들?|여섯들)에게\s*거점을\s*뺏기면\s*안\s*돼",
    r"(?:화물|화불|파울)이\s*이동\s*중이야",
    r"(?:저기|거기)\s*화물을\s*옮기고\s*있어",
    r"(?:화물|사물)을\s*멈춰야\s*해",
    r"이번이\s*마지막\s*공격입니다",
    r"총력을\s*다하십시오",
    r"내면의\s*힘을\s*폭발시켜",
    r"저격수야\s*다들\s*머리\s*조심해",
    r"경계를\s*늦히지\s*마요",
)))


def clean_suggestion(text):
    text = unicodedata.normalize("NFC", text).replace("？", "?")
    return " ".join("".join(char if char.isalnum() or char == "?" else " " for char in text).split())


def without_game_callouts(text):
    remainder, count = GAME_CALLOUT.subn(" ", text)
    return clean_suggestion(remainder) if count else text, count


def local_draft(project):
    for filename in ("latest-capcut.json", "export.json"):
        found = project.report_path.with_name(filename)
        if found.is_file():
            draft = Path(read(found)["folder"]) / "draft_info.json"
            if draft.is_file():
                return draft
    return None


def capcut_lines(path):
    draft = read(path)
    materials = {row["id"]: row for row in draft["materials"].get("texts", []) if row.get("type") == "subtitle"}
    cues = []
    for track in draft["tracks"]:
        if track["type"] != "text":
            continue
        for segment in track.get("segments", []):
            row = materials.get(segment["material_id"])
            slot = segment.get("target_timerange")
            if not row or not slot or not slot["duration"]:
                continue
            text = subtitle_text(row).strip()
            if text:
                cues.append(dict(start=slot["start"]/1e6, end=(slot["start"]+slot["duration"])/1e6, text=text))
    return sorted(cues, key=lambda row: (row["start"], row["end"]))


def work_segments(project, decisions, draft):
    if draft is None:
        cursor = 0.
        for left, right in edit_intervals(project.items, decisions, project.duration):
            start, end = left/1e6, right/1e6
            yield project.video, start, end, cursor
            cursor += end - start
        return
    parsed = parse_draft(draft)
    main_track = next((row["track_index"] for row in parsed["clips"]
                       if row["source_path"] and Path(row["source_path"]).resolve() == project.video), None)
    if main_track is None:
        raise ValueError("원본에 해당하는 캡컷 트랙을 찾지 못했습니다.")
    for clip in parsed["clips"]:
        if clip["track_index"] != main_track or not clip["source_range"] or not clip["timeline_range"]:
            continue
        a, b = clip["source_range"], clip["timeline_range"]
        if clip["speed"] != 1 or clip["reverse"] or abs((a["end"]-a["start"])-(b["end"]-b["start"])) > .05:
            raise ValueError("배속·역재생 클립은 캡컷에서 자동 자막을 먼저 생성하세요.")
        source = Path(clip["source_path"])
        if not source.is_file():
            raise ValueError(f"자막을 만들 영상 클립을 읽지 못했습니다. {source.name}")
        yield source, a["start"], a["end"], b["start"]


def transcribe(segments, progress):
    binary = BUILD/"whisper-cli"
    if not binary.is_file() or not DEFAULT_MODEL.is_file():
        raise ValueError("로컬 Whisper 모델을 찾지 못했습니다.")
    windows = []
    for source, left, end, timeline in segments:
        cursor = left
        while cursor < end - .01:
            right = min(cursor+27, end)
            if right - cursor >= .3:
                windows.append((source, cursor, right, timeline+cursor-left))
            cursor = right
    if not windows:
        raise ValueError("자막을 생성할 확정 컷이 없습니다.")
    output = []
    with TemporaryDirectory(prefix="auto-cut-captions-") as temp:
        for index in range(0, len(windows), 10):
            batch = windows[index:index+10]
            paths = [Path(temp)/f"{index+i}.wav" for i in range(len(batch))]
            for path, (source, left, right, _) in zip(paths, batch, strict=True):
                extract_audio(source, left, right, path)
            subprocess.run([str(binary), "-m", str(DEFAULT_MODEL), "-l", "ko", "-t", "4",
                            "-np", "-ojf", *map(str, paths)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for path, (_, left, right, timeline) in zip(paths, batch, strict=True):
                output.extend(dict(start=row["start_seconds"], end=row["end_seconds"], text=row["text"],
                                   confidence=row.get("token_confidence"))
                              for row in whisper_speech(read(Path(str(path)+".json")), timeline, timeline+right-left))
            progress(f"자막 생성 {min(index+len(batch),len(windows))}/{len(windows)}")
    return output


def prior_corrections(current):
    folders = (ROOT/"output/full-first-pass", ROOT/"output/web-uploads")
    paths = {current}
    for folder in folders:
        paths.update(folder.glob("*/caption-fixes.json"))
    return [entry for path in sorted(paths) if path.is_file() for entry in read(path).values()
            if entry.get("corrected") and not entry.get("excluded")]


def options_for(cue, lexicon, fixes):
    rules = defaultdict(set)
    for row in lexicon.get("corrections", []):
        rules[row["heard"]].add(row["suggested"])
    for entry in fixes:
        old, new = words(entry["original"]), words(entry["corrected"])
        for op,i,j,k,l in SequenceMatcher(None, old, new).get_opcodes():
            if op == "replace" and j-i == 1 and l-k == 1:
                rules[old[i]].add(new[k])
    text = cue["text"]
    known = {row["word"] for row in lexicon.get("glossary", [])}
    vocabulary = [row["word"] for row in lexicon.get("glossary", []) if row["occurrences"] >= 3
                  and len(row["word"]) >= 4]
    particles = {"에", "에서", "를", "을", "이", "가", "은", "는", "로", "으로", "도", "만", "까지", "랑", "하고", "에게", "의"}
    for word in words(text):
        if (word in known or word in rules or len(word) < 4
                or any(word.startswith(base) and word[len(base):] in particles for base in known)):
            continue
        close = [candidate for candidate in vocabulary if abs(len(candidate)-len(word)) <= 1
                 and SequenceMatcher(None, candidate, word).ratio() >= .80]
        if len(close) == 1:
            rules[word].add(close[0])
    matched = {word: sorted(rules[word]) for word in words(text) if rules[word]}
    reasons = []
    if matched:
        reasons.append("기존 표기와 유사한 단어")
    if cue.get("confidence") is not None and cue["confidence"] < .65:
        reasons.append("Whisper 인식 신뢰도가 낮음")
    if re.search(r"\b([가-힣]{2,})\s+\1\s+\1\b", text):
        reasons.append("반복 인식 확인")
    suggestions = [WORD.sub(lambda m: replacement if m[0] == token else m[0], text)
                   for token, alternatives in matched.items() for replacement in alternatives]
    return reasons, list(dict.fromkeys(suggestions))


def review(project, decisions, progress):
    draft = local_draft(project)
    cues = capcut_lines(draft) if draft else []
    origin = "capcut" if cues else "whisper"
    segments = list(work_segments(project, decisions, draft)) if not cues else []
    identity = (str(draft), draft.stat().st_mtime_ns) if draft else None
    key = sha256(repr((identity, segments, cues)).encode()).hexdigest()
    cache = project.report_path.with_name("caption-cache.json")
    if origin == "whisper":
        existing = read(cache) if cache.is_file() else {}
        if existing.get("key") == key:
            cues = existing["cues"]
        else:
            cues = transcribe(segments, progress)
            write(cache, {"key": key, "cues": cues})
    save_path = project.report_path.with_name("caption-fixes.json")
    saved = read(save_path) if save_path.is_file() else {}
    lexicon_path = ROOT/"output/style-validation/1228-recut-feedback/caption-lexicon.json"
    lexicon = read(lexicon_path) if lexicon_path.is_file() else {}
    fixes = prior_corrections(save_path)
    feedback_dir = ROOT/"output/style-validation/caption-feedback"
    feedback = [read(path) for path in sorted(feedback_dir.glob("*.json"))]
    audit_path = project.report_path.with_name("caption-audit.json")
    audit = read(audit_path) if origin == "capcut" and audit_path.is_file() else {}
    verified_flags = {(row["start"], row["original"]): row for row in audit.get("rows", [])}
    if draft is None or str(draft) != audit.get("draft"):
        verified_flags = {}
    removed, mixed, review_rows, filtered = [], [], [], []
    for cue in cues:
        cue["id"] = sha256(repr((origin,cue["start"],cue["end"],cue["text"])).encode()).hexdigest()[:24]
        speech, count = without_game_callouts(cue["text"])
        if count and not any(char.isalnum() for char in speech):
            removed.append(cue)
            continue
        if count:
            mixed.append(cue)
            cue["export_text"] = speech
        filtered.append(cue)

    all_rows = []
    for i, cue in enumerate(filtered):
        reasons, suggestions = options_for(cue, lexicon, fixes)
        flag = verified_flags.get((cue["start"], cue["text"]))
        learned = [suggestion for model in feedback for suggestion in learned_suggestions(cue["text"], model)]
        if learned:
            reasons = ["직접 수정한 자막과 문맥 일치", *reasons]
            suggestions = learned
        elif flag:
            reasons = [flag["reason"], *reasons]
            suggestions = [*flag["suggestions"], *suggestions]
        elif origin == "capcut" and reasons == ["반복 인식 확인"]:
            reasons = []
        if "export_text" in cue:
            reasons.insert(0, "게임 대사를 뺀 나머지 확인")
            suggestions.insert(0, cue["export_text"])
        suggestions = [clean_suggestion(without_game_callouts(suggestion)[0]) for suggestion in suggestions]
        suggestions = [option for option in dict.fromkeys(suggestions)
                       if any(char.isalnum() for char in option) and option != cue["text"]]
        stored = saved.get(cue["id"], {})
        row = {**cue, "before": filtered[i-1]["text"] if i else "",
               "after": filtered[i+1]["text"] if i+1 < len(filtered) else "",
               "reasons": reasons, "suggestions": suggestions, "flagged": bool(reasons),
               "corrected": stored.get("corrected"), "excluded": stored.get("excluded", False),
               "missed": stored.get("missed", False)}
        all_rows.append(row)
        if reasons or cue["id"] in saved:
            review_rows.append(row)
    document = dict(origin=origin, cues=filtered, rows=review_rows, all_rows=all_rows,
                    excluded_game_captions=removed, trimmed_game_captions=mixed, total=len(cues))
    write(project.report_path.with_name("caption-review.json"),document)
    refresh_srt(project)
    return {"origin":origin, "total":len(cues), "rows":review_rows, "export_total":len(filtered), "all_rows":all_rows,
            "excluded_game":len(removed), "trimmed_game":len(mixed)}


def correction_record(cue, corrected, origin):
    if not isinstance(corrected, str) or not corrected.strip() or len(corrected) > 1000:
        raise ValueError("수정 자막을 1~1000자로 입력하세요.")
    normalized = corrected.strip()
    adopted = normalized in cue.get("suggestions", [])
    return {"original": cue["text"], "corrected": normalized,
            "start": cue["start"], "end": cue["end"], "origin": origin,
            "method": "suggestion" if adopted else "manual",
            "missed": not cue.get("flagged", True) and normalized != cue["text"]}


def save_correction(project, cue_id, corrected):
    review = read(project.report_path.with_name("caption-review.json"))
    cue = next((row for row in review.get("all_rows", review["rows"]) if row["id"] == cue_id), None)
    if cue is None:
        raise ValueError("현재 검토 목록에서 자막을 찾을 수 없습니다.")
    path = project.report_path.with_name("caption-fixes.json")
    data = read(path) if path.is_file() else {}
    data[cue_id] = correction_record(cue, corrected, review["origin"])
    write(path,data)
    refresh_srt(project)
    return data[cue_id]


def set_caption_excluded(project, cue_id, excluded):
    if type(excluded) is not bool:
        raise ValueError("제외 상태가 올바르지 않습니다.")
    review = read(project.report_path.with_name("caption-review.json"))
    cue = next((row for row in review.get("all_rows", review["rows"]) if row["id"] == cue_id), None)
    if cue is None:
        raise ValueError("현재 검토 목록에서 자막을 찾을 수 없습니다.")
    path = project.report_path.with_name("caption-fixes.json")
    saved = read(path) if path.is_file() else {}
    item = saved.get(cue_id, {"original": cue["text"], "start": cue["start"],
                             "end": cue["end"], "origin": review["origin"]})
    if excluded or item.get("corrected"):
        saved[cue_id] = {**item, "excluded": excluded,
                         "missed": (excluded or item.get("corrected") != cue["text"])
                         and not cue.get("flagged", True)}
    else:
        saved.pop(cue_id, None)
    write(path, saved)
    refresh_srt(project)
    return {"excluded": excluded, "corrected": item.get("corrected")}


def apply_suggestions(project, items):
    if not isinstance(items, list) or not 0 < len(items) <= 1000:
        raise ValueError("적용할 자막을 1~1000줄 선택하세요.")
    review = read(project.report_path.with_name("caption-review.json"))
    cues = {row["id"]: row for row in review["rows"]}
    requested = {}
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("잘못된 자막 제안입니다.")
        cue_id = item["id"]
        suggestion = item.get("suggestion")
        cue = cues.get(cue_id)
        if cue is None or cue_id in requested or suggestion not in cue.get("suggestions", []):
            raise ValueError("검토 목록이 바뀌었습니다. 캡션 검토를 다시 열어 주세요.")
        requested[cue_id] = correction_record(cue, suggestion, review["origin"])

    path = project.report_path.with_name("caption-fixes.json")
    saved = read(path) if path.is_file() else {}
    applied = {cue_id: record for cue_id, record in requested.items() if cue_id not in saved}
    skipped = {cue_id: saved[cue_id] for cue_id in requested if cue_id in saved}
    if applied:
        write(path, {**saved, **applied})
        refresh_srt(project)
    return {"applied": applied, "skipped": skipped}


def srt(project):
    review = read(project.report_path.with_name("caption-review.json"))
    path = project.report_path.with_name("caption-fixes.json")
    fixes = read(path) if path.is_file() else {}
    def stamp(value):
        seconds, milliseconds = divmod(round(value*1000),1000)
        minutes, seconds = divmod(seconds,60)
        hours, minutes = divmod(minutes,60)
        return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"
    entries = []
    for cue in review["cues"]:
        text = caption_output_text(cue, fixes.get(cue["id"]))
        if text.strip():
            entries.append(f"{len(entries) + 1}\n{stamp(cue['start'])} --> {stamp(cue['end'])}\n{text}\n")
    return "\n".join(entries)


def caption_output_text(cue, fix=None):
    if fix and fix.get("excluded"):
        return ""
    if fix and fix.get("corrected"):
        return without_game_callouts(fix["corrected"])[0]
    return cue.get("export_text", cue["text"])


def refresh_srt(project):
    from main import atomic_output
    path = project.report_path.with_name("reviewed-captions.srt")
    with atomic_output(path) as stream:
        stream.write(srt(project))
