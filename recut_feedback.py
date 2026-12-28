"""Learn from changes to a previously exported rough cut."""
import argparse
import json
from pathlib import Path

from capcut_parser import parse_draft
from cut_gaps import subtract_intervals
from dataset_builder import resolve_source
from hard_negative_review import gameplay_marks
from highlight_candidates import intersection, interval_seconds
from scene_feedback import LABEL_PENALTY, evaluate, supervised_windows
from scene_rank import scene_vectors
from style_model import fit, read, write
from style_refine import join_source, make_features


def train(root, capture, draft, out):
    style = root / "style-validation"
    cal = style / "objective-flow-calibration"
    first = read(root / "full-first-pass/1228-auto-edit/rough-cut.json")
    features, audio = (read(capture / name) for name in ("features.json", "audio.json"))
    hud_path = capture / "hud.json"
    if hud_path.is_file():
        hud = read(hud_path)
    else:
        records = [json.loads(line) for path in sorted(capture.glob("ocr-*.jsonl"))
                   for line in path.read_text().splitlines() if line]
        hud = gameplay_marks((row["time"], row["text"].get("queue", []))
                             for index, row in enumerate(records) if index % 2 == 0)
    if not hud:
        raise ValueError("거점 OCR 결과가 없습니다.")
    join_source(features, audio)
    source = Path(first["video"]).resolve()
    prior = read(style / "1113-scene-feedback/scene-model.json")
    if source != Path(features["video"]).resolve() or source == Path(prior["holdout"]).resolve():
        raise ValueError("학습과 검증 원본이 다르거나 분석이 다른 원본에서 나왔습니다.")
    edited = parse_draft(draft)
    original = first["keep_for_first_pass"]
    manual = resolve_source(edited, str(source))["selected_intervals"]
    # Ignore mismatches below the time precision needed for feedback.
    removed = [span for span in subtract_intervals(original, manual) if span[1]-span[0] >= .08]
    added = [span for span in subtract_intervals(manual, original) if span[1]-span[0] >= .08]
    rows, game_diffs = [], []
    for game in first["matches"]:
        if game["result"] not in ("win", "draw"):
            continue
        a, b = game["start_time"], game["end_time"]
        window = [[a,b]]
        positives = intersection(window, manual)
        # Only parts previously shown in the automatic edit can supply negative labels.
        negatives = intersection(window, removed)
        if not positives:
            continue
        rows.extend(supervised_windows(scene_vectors(make_features(features, audio, a, b), hud),
                                       positives, negatives))
        game_diffs.append({"id": game["match_id"], "start": a, "end": b,
                           "manual_seconds": interval_seconds(positives),
                           "removed_seconds": interval_seconds(negatives),
                           "added_seconds": interval_seconds(intersection(window, added))})
    if not rows:
        raise ValueError("경기 안에서 학습할 재편집 판정이 없습니다.")
    snapshot = {"project": "1228-manual-recut", "video": str(source), "candidate_count":len(rows),
                "matches": len(game_diffs)}
    model = {**prior, "model":"scene_context_ranker_with_recut", "training":[*prior["training"],snapshot],
             "weights":fit(rows, LABEL_PENALTY, prior=prior["weights"])}
    report = {"automatic_source_seconds":interval_seconds(original),
              "manual_source_seconds":interval_seconds(manual), "manual_timeline_seconds":edited["duration_seconds"],
              "added":added, "removed":removed, "added_seconds":interval_seconds(added),
              "removed_seconds":interval_seconds(removed),"games":game_diffs,
              "training_rows":len(rows), "source_draft":str(draft), "holdout":prior["holdout"]}
    write(out/"recut-comparison.json",report)
    write(out/"scene-model.json",model)
    write(out/"training-input"/"features.json",features)
    write(out/"training-input"/"audio.json",audio)
    write(out/"training-input"/"hud.json",hud)
    validation_data = read(style/"features/features-1113.json")
    base = read(style/"1113-flow-protected/rough-cut.json")
    previous = read(style/"1113-independent-scenes/rough-cut.json")
    plan, evaluation = evaluate(model, prior, base, previous, validation_data,
        read(root/"full-first-pass/1113-full/audio-features-full.json"),
        read(cal/"hud-1113.json"), read(cal/"budget-model.json"),
        read(cal/"donor-protection-model.json")["config"])
    write(out/"1113-holdout"/"comparison.json",evaluation)
    write(out/"1113-holdout"/"rough-cut.json",plan)
    print(report["added_seconds"],report["removed_seconds"],len(rows))
    print(evaluation["old"]["both_kept_seconds"],evaluation["new"]["both_kept_seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("root", "capture", "draft", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    train(args.root,args.capture,args.draft,args.output)
