"""Shared review decisions and the corresponding per-scene learning labels."""

import math

from cut_gaps import subtract_intervals


def validated_boundary(item, bounds, duration):
    if (not isinstance(bounds, list) or len(bounds) != 2
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in bounds)):
        raise ValueError("시작과 끝을 원본 영상 시각으로 입력하세요.")
    start, end = (round(value, 6) for value in bounds)
    if not 0 <= start < end <= duration or max(start, item["start"]) >= min(end, item["end"]):
        raise ValueError("새 경계는 영상 범위 안에 있고 기존 장면과 겹쳐야 합니다.")
    return [start, end]


def chosen_ranges(item, decision):
    scene = [[item["start"], item["end"]]]
    choice = decision.get("decision")
    if choice == "keep":
        return scene, []
    if choice == "cut":
        return [], scene
    if choice == "boundary":
        selected = [decision["adjusted_seconds"]]
        return selected, subtract_intervals(scene, selected)
    return [], []


def scene_labels(project, decisions):
    labels = []
    for item in project.items:
        decision = decisions.get(item["id"])
        if not decision:
            continue
        kept, removed = chosen_ranges(item, decision)
        label = {"scene_id": item["id"], "decision": decision["decision"],
                       "original_seconds": [item["start"], item["end"]],
                       "kept": kept, "removed": removed, "group": item["group"],
                       "signals": item.get("reasons", []), "reviewed_at": decision["reviewed_at"]}
        if "review_kind" in item:
            label.update(review_kind=item["review_kind"], difference_direction=item["difference_direction"])
        labels.append(label)
    return {"version": 1, "source_video": str(project.video), "source_report": str(project.report_path),
            "labels": labels}
