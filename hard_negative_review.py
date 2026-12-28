"""Find reviewable omitted combat in confirmed, manually edited matches."""

import argparse
import csv
import json
from pathlib import Path

from capcut_parser import merge_intervals, parse_draft
from config import ROI
from dataset_builder import resolve_source
from feedback_exchange import ranked_candidates
from highlight_candidates import intersection, interval_seconds
from independent_scenes import score_sources
from objective_flow import OBJECTIVE, PERCENT, activity, marked_fraction, mean_activity
from rough_audio import scan_scope_audio
from scene_rank import scene_vectors
from screen_detector import VisionOCR, compact
from style_features import extract
from style_model import read, write
from style_refine import allocate, make_features, score_windows, timecode
from video_reader import frames, video_duration

QUEUE_SIZE_PER_MATCH = 8
REVIEW_CONFIG = {"min_seconds": 8., "span_seconds": 25., "connected": False, "spacing_seconds": 2.}


def edited_matches(matches, manual):
    """Use confirmed games with multiple edits and stay between the first/last used clips."""
    for game in matches:
        a, b = game["start_time"], game["end_time"]
        if a is None or b - a < 90 or game["result"] not in ("win", "draw"):
            continue
        selected = intersection([[a, b]], manual)
        if len(selected) >= 2 and interval_seconds(selected) >= 30:
            yield game, selected


def gameplay_marks(records):
    marks = []
    last_time, last_values = None, []
    for time, lines in records:
        text = "".join(compact(line) for line in lines)
        values = sorted(float(value.rstrip(" %")) for line in lines for value in PERCENT.findall(line))
        context = bool(OBJECTIVE.search(text) or len(values) >= 2)
        progress = (last_time is not None and 0 < time - last_time <= 4 and bool(values)
                    and len(values) == len(last_values)
                    and any(.25 <= abs(a - b) <= 20 for a, b in zip(values, last_values)))
        if context or progress:
            marks.append([time, context, progress])
        last_time, last_values = time, values
    return marks


def scan_marks(video, zones, ocr_log):
    if ocr_log:
        with ocr_log.open(encoding="utf-8") as stream:
            rows = (json.loads(line) for line in stream)
            return gameplay_marks((row["time"], row["text"].get("queue", []))
                                  for row in rows if int(row["time"]) % 2 == 0)
    marks = []
    with VisionOCR({"queue": ROI["queue"]}) as ocr:
        for a, b in zones:
            with frames(video, .5, a, b) as sampled:
                marks.extend(gameplay_marks((time, [line["text"] for line in ocr.recognize(frame)["queue"]])
                                            for time, frame in sampled))
    return marks


def build(project, video, draft, matches_path, ocr_log, folder, output_root):
    calibration = output_root / "style-validation" / "objective-flow-calibration"
    known = read(calibration / "scene-model.json")
    source = video.resolve()
    if source in {Path(known["holdout"]).resolve(), *(Path(row["video"]).resolve() for row in known["training"])}:
        raise ValueError("기존 학습·검증 원본은 새 검토 대기열에 넣을 수 없습니다.")
    info = resolve_source(parse_draft(draft), str(source))
    match_report = read(matches_path)
    if Path(match_report["video"]).resolve() != source:
        raise ValueError("경기 분석 원본이 다릅니다.")
    duration = video_duration(video)
    if info["duration_seconds"] is None or abs(info["duration_seconds"] - duration) > 1:
        raise ValueError("캡컷에 기록된 길이와 원본 길이가 다릅니다.")
    manual = merge_intervals(info["selected_intervals"])
    games = list(edited_matches(match_report["matches"], manual))
    if not games:
        raise ValueError(f"실제로 편집한 경기를 확인하지 못했습니다. {project}")
    zones = [[game["start_time"], game["end_time"]] for game, _ in games]
    folder.mkdir(parents=True, exist_ok=True)

    feature_path, audio_path, hud_path = (folder / name for name in ("features.json", "audio.json", "hud.json"))
    feature_zones = merge_intervals((int(a // 5) * 5, b) for a, b in zones)
    if not feature_path.exists():
        write(feature_path, extract(video, feature_zones))
    if not audio_path.exists():
        try:
            audio = scan_scope_audio(video, zones)
        except (ValueError, OSError) as error:
            raise ValueError(f"오디오 특징 추출 실패 {project}") from error
        write(audio_path, {"video": str(source), "duration_seconds": duration, **audio})
    if not hud_path.exists():
        write(hud_path, scan_marks(video, zones, ocr_log))

    features, audio, hud = (read(path) for path in (feature_path, audio_path, hud_path))
    model = read(output_root / "style-validation" / "1113-independent-scenes" / "independent-model.json")
    donor = read(calibration / "budget-model.json")
    learned = read(output_root / "style-validation" / "style-model.json")
    keep_fraction = learned["per_match_fraction"]
    rows, baseline = [], []
    for (game, edited), zone in zip(games, zones, strict=True):
        start, end = zone
        windows = make_features(features, audio, start, end)
        context = score_windows(windows, donor["weights"], "context", 1)
        baseline += allocate(context, [zone], [], (end - start) * keep_fraction)
        local = [(a, b, vector["context_audio"]) for a, b, vector in windows]
        scores = score_sources(context, scene_vectors(windows, hud), local,
                               model["weights"], model["local_weights"], .35, .5)
        motion = activity(features, start, end)
        combined = [(a, b, .7 * score + .3 * mean_activity(motion, a, b)) for a, b, score in scores]
        span = [[edited[0][0], edited[-1][1]]]
        # Keep high-scoring challenge examples wholly outside the existing CapCut cut.
        candidates = ranked_candidates(edited, span, [], combined, REVIEW_CONFIG)
        chosen = []
        count = 0
        for score, a, b in candidates:
            if intersection([[a, b]], chosen):
                continue
            active = mean_activity(motion, a, b)
            _, progress = marked_fraction(hud, a, b)
            if active < .46 and progress < .20:
                continue
            chosen = merge_intervals(chosen + [[a, b]])
            rows.append(dict(start_seconds=a, end_seconds=b, kind="independent_omitted",
                             direction="capcut_omitted", model_score=round(score, 6),
                             match_id=game["match_id"], capcut_seconds=0,
                             activity_score=round(active, 4), objective_progress=round(progress, 4)))
            count += 1
            if count >= QUEUE_SIZE_PER_MATCH:
                break
    rows.sort(key=lambda row: (-row["model_score"], row["start_seconds"]))
    for order, row in enumerate(rows, 1):
        row["review_order"] = order
    if not rows:
        raise ValueError(f"검토 후보가 없습니다. {project}")
    plan = dict(video=str(source), duration_seconds=duration, scope_kind="independent_omitted_review",
                scope=zones, review_only=True, label_role="training_feedback", review_candidates=rows,
                model_kept=merge_intervals(baseline), exclusion_candidates=[],
                capcut_comparison=dict(draft=str(draft.resolve())))
    write(folder / "rough-cut.json", plan)
    write(folder / "training-source.json", {
        "id": project, "features": str(feature_path), "audio": str(audio_path), "hud": str(hud_path),
        "queue": str(folder), "draft": str(draft.resolve()),
        "matches": [{"start": g["start_time"], "end": g["end_time"], "result": g["result"],
                     "id": g["match_id"]} for g, _ in games],
    })
    with (folder / "review-order.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["review_order", "match_id", "start_time", "end_time", "model_score"])
        writer.writerows([r["review_order"], r["match_id"], timecode(r["start_seconds"]),
                          timecode(r["end_seconds"]), r["model_score"]] for r in rows)
    print(project, f"{len(games)}경기 · {len(rows)}장면", flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ("video", "draft", "matches", "output", "root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--ocr-log", type=Path)
    args = parser.parse_args()
    build(args.project, args.video, args.draft, args.matches, args.ocr_log, args.output, args.root)


if __name__ == "__main__":
    main()
