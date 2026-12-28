"""Fine-tune the saved scene ranker on explicit review labels and evaluate a fixed-length cut."""

import argparse
from collections import Counter
from pathlib import Path

from capcut_parser import merge_intervals
from cut_gaps import subtract_intervals
from edit_benchmark import capcut_intervals
from highlight_candidates import intersection, interval_seconds
from scene_rank import apply_scene, compare, notes_for_source, scene_value_report, scene_vectors
from style_model import fit, read, write
from style_refine import join_source, make_features

LABEL_PENALTY = .10


def reviewed_ranges(labels):
    kept, removed = [], []
    for row in sorted(labels, key=lambda label: label.get("reviewed_at", "")):
        kept = merge_intervals(subtract_intervals(kept, row["removed"]) + row["kept"])
        removed = merge_intervals(subtract_intervals(removed, row["kept"]) + row["removed"])
    return kept, removed


def supervised_windows(scenes, kept, removed):
    for start, end, features in scenes:
        window = [[start, end]]
        yes = interval_seconds(intersection(window, kept))
        no = interval_seconds(intersection(window, removed))
        # Coverage weights the evidence. Unreviewed time has no positive or negative target.
        if yes + no > 0:
            yield features, yes / (yes + no), yes + no


def train(prior, manifest, queue_root, holdout):
    if Path(prior["holdout"]).resolve() != holdout:
        raise ValueError("이전 모델과 검증 원본이 다릅니다.")
    sources = {row["project"]: Path(row["video"]).resolve() for row in prior["training"]}
    if (set(sources) != {"1023", "0915"} or holdout in sources.values()
            or {row["id"] for row in manifest} != set(sources) or len(manifest) != len(sources)):
        raise ValueError("1023·0915만 학습에 사용할 수 있습니다.")
    training, all_rows = [], []
    for row in manifest:
        project = row["id"]
        features, audio, hud = (read(Path(row[name])) for name in ("features", "audio", "hud"))
        source = Path(features["video"]).resolve()
        if source != sources[project]:
            raise ValueError(f"학습 원본이 이전 모델과 다릅니다. {project}")
        join_source(features, audio)
        queue_dir = queue_root / f"{project}-feedback"
        label_path = queue_dir / "review-decisions.json"
        raw_labels = read(label_path)
        if Path(raw_labels["source_report"]).resolve() != (queue_dir / "rough-cut.json").resolve():
            raise ValueError(f"다른 검토 화면의 판정입니다. {project}")
        labels = notes_for_source({"review_labels": str(label_path)}, source)
        kept, removed = reviewed_ranges(labels)
        windows = []
        for match in row["matches"]:
            start, end = match["start"], match["end"]
            if intersection([[start, end]], kept + removed):
                scenes = scene_vectors(make_features(features, audio, start, end), hud)
                windows.extend(supervised_windows(scenes, kept, removed))
        if not windows:
            raise ValueError(f"학습할 저장 판정이 없습니다. {project}")
        all_rows.extend(windows)
        training.append(dict(project=project, video=str(source), review_count=len(labels),
                             decisions=dict(Counter(label["decision"] for label in labels)),
                             kept_seconds=interval_seconds(kept), cut_seconds=interval_seconds(removed),
                             candidate_count=len(windows), labels=str(label_path)))
    return {**prior, "model": "scene_context_ranker_review_feedback",
            "weights": fit(all_rows, LABEL_PENALTY, prior=prior["weights"]),
            "training": training, "feedback_penalty": LABEL_PENALTY}


def evaluate(model, prior, baseline, previous, features, audio, hud, budget, policy):
    # Use the already calibrated exchange settings for a paired experiment.
    control, control_scores, prior_scores, scenes = apply_scene(
        prior, features, audio, hud, baseline, budget, policy, experimental=True)
    plan, scores, _, _ = apply_scene(
        model, features, audio, hud, baseline, budget, policy, experimental=True)
    report = compare(previous, plan)
    old, new = previous["keep_for_first_pass"], plan["keep_for_first_pass"]
    def differences(left, right):
        spans = subtract_intervals(left, right)
        return [{"start_seconds": a, "end_seconds": b, "duration_seconds": round(b - a, 6),
                 "manual_overlap_seconds": interval_seconds(intersection([[a, b]], manual))}
                for a, b in spans]

    manual, _ = capcut_intervals(Path(previous["capcut_comparison"]["draft"]),
                                 previous["video"], previous["scope"])
    edited = [[match["start_time"], match["end_time"]] for match in previous["matches"]
              if intersection([[match["start_time"], match["end_time"]]], manual)]
    ranked = [row for row in scenes if intersection([[row[0], row[1]]], edited)]
    report.update(added=differences(new, old), removed=differences(old, new),
                  training=model["training"], holdout=model["holdout"],
                  exchange_config=prior["experiment"],
                  same_policy_control=compare(control, plan),
                  scene_ranking={"base_signals": scene_value_report(prior_scores, ranked, manual),
                                 "before_feedback": scene_value_report(control_scores, ranked, manual),
                                 "after_feedback": scene_value_report(scores, ranked, manual)})
    if abs(report["previous_total_seconds"] - report["ranked_total_seconds"]) > 1e-5:
        raise ValueError("검증 결과가 이전 컷과 같은 길이가 아닙니다.")
    if report["loss_seconds"] or report["wait_seconds"]:
        raise ValueError("검증 결과에 패배 경기 또는 대기 구간이 들어갔습니다.")
    return plan, report


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    style = root / "style-validation"
    cal = style / "objective-flow-calibration"
    prior = read(cal / "scene-model.json")
    features = read(style / "features" / "features-1113.json")
    model = train(prior, read(cal / "scene-training.json"), style / "scene-disagreement",
                  Path(features["video"]).resolve())
    plan, report = evaluate(
        model, prior, read(style / "1113-flow-protected" / "rough-cut.json"),
        read(style / "1113-scene-rank" / "rough-cut.json"), features,
        read(root / "full-first-pass" / "1113-full" / "audio-features-full.json"),
        read(cal / "hud-1113.json"), read(cal / "budget-model.json"),
        read(cal / "donor-protection-model.json")["config"])
    write(args.output / "scene-model.json", model)
    write(args.output / "rough-cut.json", plan)
    write(args.output / "comparison.json", report)


if __name__ == "__main__":
    main()
