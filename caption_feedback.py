"""Learn review suggestions from edited CapCut captions aligned on source time."""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import unicodedata

from capcut_parser import merge_intervals, parse_draft, path_key
from caption_review import words
from highlight_candidates import intersection, interval_seconds
from style_model import write


def source_clips(draft, video):
    clips = [clip for clip in parse_draft(draft)["clips"]
             if clip["source_path"] and path_key(clip["source_path"]) == path_key(video)
             and clip["source_range"] and clip["timeline_range"] and clip["speed"] == 1
             and not clip["reverse"]]
    if not clips:
        raise ValueError("캡컷 프로젝트에서 같은 원본 영상 트랙을 찾지 못했습니다.")
    track = min(clip["track_index"] for clip in clips)
    return [clip for clip in clips if clip["track_index"] == track]


def source_parts(cue, clips):
    pieces = []
    for clip in clips:
        timeline, source = clip["timeline_range"], clip["source_range"]
        a, b = max(cue["start"], timeline["start"]), min(cue["end"], timeline["end"])
        if b > a:
            offset = source["start"]-timeline["start"]
            pieces.append((a+offset, b+offset))
    return merge_intervals(pieces)


def overlap_groups(original, final):
    """Match cues that share the same speech after edits, including merged/split captions."""
    neighbours = defaultdict(set)
    for i, left in enumerate(original):
        for j, right in enumerate(final):
            shared = interval_seconds(intersection(left["source"], right["source"]))
            shortest = min(left["end"]-left["start"], right["end"]-right["start"])
            if shared >= .15 and shared >= .45 * shortest:
                neighbours[("original", i)].add(("final", j))
                neighbours[("final", j)].add(("original", i))
    visited = set()
    for key in neighbours:
        if key in visited:
            continue
        stack = [key]
        group = defaultdict(list)
        visited.add(key)
        while stack:
            node = stack.pop()
            group[node[0]].append(node[1])
            for peer in neighbours[node] - visited:
                visited.add(peer)
                stack.append(peer)
        yield sorted(group["original"]), sorted(group["final"])


def similarity(a, b):
    return SequenceMatcher(None, unicodedata.normalize("NFD", a),
                           unicodedata.normalize("NFD", b), autojunk=False).ratio()


def token_rules(examples):
    evidence = defaultdict(list)
    for row in examples:
        if row["kind"] != "text_changed" or row["alignment"] != "one_to_one":
            continue
        old, new = words(row["original"][0]["text"]), words(row["final"][0]["text"])
        if not old or not new or similarity("".join(old), "".join(new)) < .48:
            continue
        for action,i,j,k,l in SequenceMatcher(None,old,new,autojunk=False).get_opcodes():
            if action != "replace" or not 1 <= j-i <= 2 or not 1 <= l-k <= 2:
                continue
            heard, preferred = tuple(old[i:j]), tuple(new[k:l])
            if min(len("".join(heard)),len("".join(preferred))) < 2:
                continue
            if similarity("".join(heard),"".join(preferred)) < .48:
                continue
            left = old[i-1] if i and k and old[i-1] == new[k-1] else ""
            right = old[j] if j < len(old) and l < len(new) and old[j] == new[l] else ""
            if left or right:
                evidence[(heard,preferred,left,right)].append(row["final"][0]["start"])
    return [dict(heard=heard, suggested=preferred, left=left, right=right, evidence=times)
            for (heard,preferred,left,right),times in sorted(evidence.items(),key=lambda entry:-len(entry[1]))]


def learned_suggestions(text, model):
    line = words(text)
    if not line:
        return []
    exact = [item["suggested"] for item in model.get("exact", []) if list(item["heard"]) == line]
    proposals = []
    for rule in model.get("rules", []):
        width = len(rule["heard"])
        for i in range(len(line)-width+1):
            end = i+width
            if line[i:end] != list(rule["heard"]):
                continue
            if rule["left"] and (i == 0 or line[i-1] != rule["left"]):
                continue
            if rule["right"] and (end == len(line) or line[end] != rule["right"]):
                continue
            proposals.append(" ".join([*line[:i], *rule["suggested"], *line[end:]]))
    return list(dict.fromkeys(exact + proposals))


def learn(before_path, after_path, video):
    from web_captions import capcut_lines, without_game_callouts

    before_clips, after_clips = source_clips(before_path,video), source_clips(after_path,video)
    before = [{**row, "source":source_parts(row,before_clips)} for row in capcut_lines(before_path)]
    after = [{**row, "source":source_parts(row,after_clips)} for row in capcut_lines(after_path)]
    examples, seen_before, seen_after = [], set(), set()
    for left,right in overlap_groups(before,after):
        seen_before.update(left)
        seen_after.update(right)
        old, new = [before[i] for i in left], [after[j] for j in right]
        changed = [x["text"] for x in old] != [x["text"] for x in new]
        shape = "one_to_one" if len(left)==len(right)==1 else "split_or_merge"
        examples.append(dict(kind="text_changed" if changed else "same_text",
                             alignment=shape, original=old, final=new))
    kept = merge_intervals((clip["source_range"]["start"],clip["source_range"]["end"]) for clip in after_clips)
    for i,cue in enumerate(before):
        if i in seen_before:
            continue
        coverage = interval_seconds(intersection(cue["source"],kept))
        speech, flag = without_game_callouts(cue["text"])
        omitted = flag and not words(speech)
        kind = ("source_unmapped" if coverage < .60*(cue["end"]-cue["start"]) else
                "game_callout_omitted" if omitted else "caption_omitted")
        examples.append(dict(kind=kind, original=[cue], final=[]))
    for j,cue in enumerate(after):
        if j not in seen_after:
            examples.append(dict(kind="new_or_unaligned",original=[],final=[cue]))

    exact = defaultdict(set)
    for row in examples:
        if row["kind"] != "text_changed" or row["alignment"] != "one_to_one":
            continue
        old, new = row["original"][0]["text"],row["final"][0]["text"]
        # Offer a verified full-line correction only for the same recognised words.
        if words(old) != words(new) and len(words(old))>=2 and similarity(old,new)>=.48:
            exact[tuple(words(old))].add(new)
    return dict(version=1, source_video=str(video), initial=str(before_path), final=str(after_path),
                counts=dict(initial=len(before), final=len(after), aligned_initial=len(seen_before),
                            aligned_final=len(seen_after),
                            **Counter(row["kind"] for row in examples)),
                exact=[dict(heard=k,suggested=next(iter(v))) for k,v in exact.items() if len(v)==1],
                rules=token_rules(examples), examples=examples)


def main():
    parser=argparse.ArgumentParser()
    for key in ("initial","final","video","output"):
        parser.add_argument("--"+key,required=True,type=Path)
    args=parser.parse_args()
    result=learn(args.initial,args.final,args.video)
    write(args.output,result)
    print(result["counts"],"exact",len(result["exact"]),"context",len(result["rules"]))


if __name__=="__main__":
    main()
