"""Measure source-time agreement against a manually edited CapCut project."""

import argparse
import csv
import json
import math
from pathlib import Path

from capcut_parser import merge_intervals, parse_draft
from cut_gaps import subtract_intervals
from dataset_builder import resolve_source
from highlight_candidates import intersection, interval_seconds
from review_server import DEFAULT_RESULTS


def scopes(report):
    whole = [[0, report["duration_seconds"]]]
    analyzed = intersection(whole, merge_intervals(report["scope"]))
    return whole, analyzed


def capcut_intervals(draft_path, video, whole):
    parsed = parse_draft(draft_path)
    source = resolve_source(parsed, video)
    if source["duration_seconds"] and abs(source["duration_seconds"] - whole[0][1]) > 1:
        raise ValueError(f"원본 영상 길이가 다른 캡컷 프로젝트입니다. {draft_path}")
    kept = intersection(whole, merge_intervals(source["selected_intervals"]))
    return kept, parsed["duration_seconds"]


def overlap_metrics(scope, auto, manual):
    auto = intersection(scope, auto)
    manual = intersection(scope, manual)
    total = interval_seconds(scope)
    auto_seconds = interval_seconds(auto)
    manual_seconds = interval_seconds(manual)
    overlap = interval_seconds(intersection(auto, manual))
    union = auto_seconds + manual_seconds - overlap

    def pct(numerator, denominator):
        return round(100 * numerator / denominator, 3) if denominator else None

    return dict(
        source_seconds=total, automatic_kept_seconds=auto_seconds, manual_kept_seconds=manual_seconds,
        automatic_removed_seconds=round(total - auto_seconds, 6),
        manual_removed_seconds=round(total - manual_seconds, 6),
        both_kept_seconds=overlap, automatic_only_seconds=round(auto_seconds - overlap, 6),
        manual_only_seconds=round(manual_seconds - overlap, 6),
        reduction_percent=pct(total - auto_seconds, total),
        kept_precision_percent=pct(overlap, auto_seconds),
        kept_recall_percent=pct(overlap, manual_seconds),
        kept_iou_percent=pct(overlap, union),
    )


def evaluate(report, export_path=None):
    whole, scope = scopes(report)
    duration = whole[0][1]
    manual, montage_seconds = capcut_intervals(Path(report["capcut_comparison"]["draft"]), report["video"], whole)
    if export_path:
        auto, export_duration = capcut_intervals(export_path, report["video"], whole)
    else:
        auto = subtract_intervals(whole, merge_intervals(report["exclusion_candidates"]))
        export_duration = None
    analyzed = interval_seconds(scope)
    blocks = []
    for start in range(0, math.ceil(duration), 1800):
        end = min(duration, start + 1800)
        window = [[start, end]]
        blocks.append(dict(start_seconds=start, end_seconds=end,
                           analyzed_seconds=interval_seconds(intersection(window, scope)),
                           **overlap_metrics(window, auto, manual)))
    return dict(
        video=Path(report["video"]).name, scope_kind=report.get("scope_kind"),
        analyzed_seconds=analyzed, analyzed_percent=round(analyzed / duration * 100, 3),
        last_analyzed_second=scope[-1][1] if scope else None,
        automatic_export_timeline_seconds=export_duration,
        manual_timeline_seconds=montage_seconds,
        whole_source=overlap_metrics(whole, auto, manual),
        analyzed_scope=overlap_metrics(scope, auto, manual),
        blocks_30_minutes=blocks,
    ), manual


def label_rows(project, duration, manual):
    """Keep label boundaries separate from fixed feature windows."""
    for start in range(0, math.ceil(duration), 5):
        end = min(start + 5, duration)
        used = interval_seconds(intersection([[start, end]], manual))
        yield [project, start, end, used, round(used / (end - start), 6)]


def main():
    parser = argparse.ArgumentParser(description="자동과 수동 컷의 원본 기준 시간 비교")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--export-1113", type=Path, help="실제 내보낸 1113 draft_info.json으로 비교")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels-csv", type=Path, help="수동 편집의 5초 구간별 사용 비율")
    args = parser.parse_args()
    paths = sorted(args.results.rglob("rough-cut.json"))
    if not paths:
        parser.error("비교할 rough-cut.json이 없습니다.")
    outputs, labels = {}, []
    for path in paths:
        project = path.parent.name
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        export = args.export_1113 if project == "1113" else None
        outputs[project], manual = evaluate(report, export)
        if args.labels_csv:
            labels.extend(label_rows(project, report["duration_seconds"], manual))
    if args.labels_csv:
        with args.labels_csv.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["project", "start_seconds", "end_seconds", "manual_used_seconds", "manual_used_ratio"])
            writer.writerows(labels)
    args.output.write_text(json.dumps(outputs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
