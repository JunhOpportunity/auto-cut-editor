"""Extract recurring caption spellings and suggest reviewable ASR corrections."""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import re
import unicodedata

from capcut_parser import parse_draft, path_key, subtitle_text
from style_model import read, write

WORD = re.compile(r"[가-힣A-Za-z0-9]+")


def words(text):
    return WORD.findall(unicodedata.normalize("NFC", text))


def captions_on_source(project, video):
    clips = [clip for clip in project["clips"] if clip["source_path"]
             and path_key(clip["source_path"]) == path_key(video)
             and clip["speed"] == 1 and not clip["reverse"] and clip["source_range"]
             and clip["timeline_range"]]
    for caption in project["subtitles"]:
        interval = caption["timeline_range"]
        if not interval or not caption["text"].strip():
            continue
        left, right = interval["start"], interval["end"]
        containing = [clip for clip in clips if clip["timeline_range"]["start"] <= left + .000002
                      and clip["timeline_range"]["end"] >= right - .000002
                      and abs(clip["source_range"]["end"]-clip["source_range"]["start"] -
                              clip["timeline_range"]["end"]+clip["timeline_range"]["start"]) < .001]
        if len(containing) != 1:
            continue
        clip = containing[0]
        offset = clip["source_range"]["start"] - clip["timeline_range"]["start"]
        yield left + offset, right + offset, caption["text"]


def mapped_pairs(captions, speech):
    for a, b, text in captions:
        matches = []
        for row in speech:
            start, end = row["start_seconds"], row["end_seconds"]
            common = min(end, b) - max(start, a)
            if common > 0 and common / max(b-a, end-start) >= .65:
                matches.append((common, row["text"]))
        if not matches:
            continue
        _, heard = max(matches)
        before, after = words(heard), words(text)
        ratio = SequenceMatcher(None, "".join(before), "".join(after)).ratio()
        if ratio >= .7 and len(before) >= 2 and len(after) >= 2:
            yield heard, text, a, b


def native_pairs(draft_path):
    draft = read(draft_path)
    texts = {row["id"]: row for row in draft.get("materials",{}).get("texts", [])
             if row.get("type") == "subtitle" and row.get("recognize_text")}
    for track in draft.get("tracks", []):
        if track["type"] != "text":
            continue
        for segment in track.get("segments", []):
            item = texts.get(segment["material_id"])
            slot = segment.get("target_timerange")
            if not item or not slot:
                continue
            before, after = item["recognize_text"], subtitle_text(item).strip()
            old, new = words(before), words(after)
            if len(old) >= 2 and len(new) >= 2 and old != new and SequenceMatcher(
                    None, "".join(old), "".join(new)).ratio() >= .7:
                yield before, after, slot["start"] / 1e6, (slot["start"] + slot["duration"]) / 1e6


def build(rows):
    occurrences, project_words = Counter(), defaultdict(set)
    evidence = defaultdict(list)
    stats = []
    for row in rows:
        project = parse_draft(Path(row["draft"]))
        name = row["project"]
        for caption in project["subtitles"]:
            for word in words(caption["text"]):
                if len(word) >= 2:
                    occurrences[word] += 1
                    project_words[word].add(name)
        speech = read(Path(row["audio"])) if row.get("audio") else None
        mapped = list(captions_on_source(project, speech["video"])) if speech else []
        pairs = list(mapped_pairs(mapped, speech["speech"])) if speech else []
        native = list(native_pairs(Path(row["draft"])))
        stats.append(dict(project=name, captions=len(project["subtitles"]), mapped_captions=len(mapped),
                          whisper_lines=len(speech["speech"]) if speech else 0, aligned_lines=len(pairs),
                          native_edited_lines=len(native)))
        for origin, before, after, a, b in [
                *(("source_whisper", *pair) for pair in pairs),
                *(("capcut_timeline", *pair) for pair in native)]:
            old, new = words(before), words(after)
            diff = SequenceMatcher(None, old, new, autojunk=False)
            for op, i, j, k, l in diff.get_opcodes():
                if op != "replace" or j-i != 1 or l-k != 1:
                    continue
                src, dst = old[i], new[k]
                if len(src) < 2 or len(dst) < 2 or SequenceMatcher(None, src, dst).ratio() < .50:
                    continue
                evidence[src, dst].append(dict(project=name, origin=origin, start_seconds=round(a, 3),
                                               end_seconds=round(b, 3), asr=before, caption=after))
    glossary = [{"word": word, "occurrences": occurrences[word], "projects": sorted(projects)}
                for word, projects in sorted(project_words.items(), key=lambda pair: (-len(pair[1]),
                                                                                    -occurrences[pair[0]], pair[0]))
                if len(projects) >= 2]
    corrections = [{"heard": before, "suggested": after, "evidence": items,
                    "historical_occurrences": occurrences[after]}
                   for (before, after), items in sorted(evidence.items(), key=lambda pair: -len(pair[1]))
                   if after in project_words and len(project_words[after]) >= 2
                   and (len(items) >= 2 or SequenceMatcher(None, before, after).ratio() >= .55)]
    return dict(projects=stats, glossary=glossary, corrections=corrections)


def suggest(srt, lexicon):
    by_token = defaultdict(list)
    for row in lexicon["corrections"]:
        by_token[row["heard"]].append(row["suggested"])
    suggestions = []
    for block in re.split(r"\r?\n\s*\r?\n", srt.strip()):
        lines = block.splitlines()
        if len(lines) < 3 or "-->" not in lines[1]:
            continue
        caption = "\n".join(lines[2:])
        options = {token: sorted(set(by_token[token])) for token in words(caption) if token in by_token}
        if options:
            suggestions.append(dict(cue=lines[0], time=lines[1], original=caption, options=options))
    return suggestions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "suggest"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lexicon", type=Path)
    args = parser.parse_args()
    result = build(read(args.input)) if args.action == "build" else suggest(
        args.input.read_text(encoding="utf-8-sig"), read(args.lexicon))
    write(args.output,result)
