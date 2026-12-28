"""Calibrate and evaluate a stand-alone gameplay recommendation pass."""

import argparse
from itertools import product
from pathlib import Path

from capcut_parser import merge_intervals
from cut_gaps import subtract_intervals
from edit_benchmark import capcut_intervals
from feedback_exchange import (calibration_inputs, diverse_candidates, exchange, ranked_candidates,
                               reviewed_gain)
from flow_budget import prepare
from highlight_candidates import intersection, interval_seconds
from protect_flow import enhance_inputs
from scene_feedback import LABEL_PENALTY
from scene_rank import compare, raw_rank, scene_vectors
from style_model import fit, probability, read, write
from style_refine import make_features


def score_sources(base, scenes, local, weights, local_weights, mix, local_mix):
    contextual = raw_rank(base, scenes, weights, mix)
    result = []
    for (a, b, score), (left, right, vector) in zip(contextual, local, strict=True):
        if (a, b) != (left, right):
            raise ValueError("장면 점수와 구간 특징의 시각이 일치하지 않습니다.")
        result.append((a, b, (1 - local_mix) * score + local_mix * probability(local_weights, vector)))
    return result


def calibrate(style, extra_sources=()):
    cal = style / "objective-flow-calibration"
    prior, donor = read(cal / "scene-model.json"), read(cal / "budget-model.json")
    manifest = read(cal / "scene-training.json")
    if sorted(row["id"] for row in manifest) != ["0915", "1023"]:
        raise ValueError("1023·0915만 사용해 독립 후보를 보정할 수 있습니다.")
    extra = [read(path) for path in extra_sources]
    project_ids = [row["id"] for row in [*manifest, *extra]]
    if len(set(project_ids)) != len(project_ids):
        raise ValueError("학습 프로젝트 식별자가 중복되었습니다.")
    inputs = [calibration_inputs(row, style / "scene-disagreement" / (row["id"] + "-feedback"),
                                 prior, donor) for row in manifest]
    inputs.extend(calibration_inputs(row, Path(row["queue"]), prior, donor) for row in extra)
    if len({row["video"] for row in inputs}) != len(inputs):
        raise ValueError("같은 원본 영상을 학습에 두 번 넣을 수 없습니다.")
    if any(not row["training"] or not row["local_training"] for row in inputs):
        raise ValueError("경기 안에 저장된 판정이 없는 학습 원본이 있습니다.")
    factors = list(product((0., .65), (0., .5, 1.)))
    configs = [dict(mix=mix, local_mix=local, margin=margin, min_seconds=minimum, span_seconds=maximum,
                    spacing_seconds=2., fraction=fraction, connected=False, diverse=True)
               for (mix, local), margin, (minimum, maximum), fraction
               in product(factors, (.02, .08, .14, .20), ((5., 15.), (8., 30.), (12., 45.)), (.05, .10))]
    folds = {}
    for held in inputs:
        others = [row for row in inputs if row is not held]
        weights = fit([sample for row in others for sample in row["training"]],
                      LABEL_PENALTY, prior=prior["weights"])
        local_weights = fit([sample for row in others for sample in row["local_training"]], .16)
        scores = {(mix, local): score_sources(held["base_scores"], held["scene_rows"], held["local_rows"],
                                               weights, local_weights, mix, local) for mix, local in factors}
        folds[held["project"]] = []
        for config in configs:
            after, _ = exchange(held["kept"], held["zones"], [], held["protected"],
                                scores[config["mix"], config["local_mix"]], config)
            result = reviewed_gain(held["kept"], after, held)
            result["keep_delta"] = round(
                interval_seconds(intersection(after, held["positive"])) -
                interval_seconds(intersection(held["kept"], held["positive"])), 6)
            folds[held["project"]].append(result)
    trials = []
    for i, config in enumerate(configs):
        outcomes = {key: values[i] for key, values in folds.items()}
        trials.append(dict(config=config, folds=outcomes,
                           delta=round(sum(row["delta"] for row in outcomes.values()), 6),
                           keep_delta=round(sum(row["keep_delta"] for row in outcomes.values()), 6),
                           swapped_seconds=sum(row["swapped_seconds"] for row in outcomes.values())))
    qualifying = [row for row in trials if row["keep_delta"] > 0 and row["delta"] > 0
                  and all(fold["delta"] >= 0 for fold in row["folds"].values())]
    def order(row):
        return row["delta"], row["keep_delta"], -row["swapped_seconds"]

    selected = max(qualifying, key=order, default=None)
    proposal_policy = selected or max(trials, key=order)
    weights = fit([sample for row in inputs for sample in row["training"]],
                  LABEL_PENALTY, prior=prior["weights"])
    local_weights = fit([sample for row in inputs for sample in row["local_training"]], .16)
    return dict(model="independent_scene_ranker", holdout=prior["holdout"], selected=selected,
                proposal_policy=proposal_policy, trials=trials,
                weights=weights, local_weights=local_weights,
                training=[{"project": row["project"], "video": row["video"]} for row in inputs],
                labels={row["project"]: row["labels"] for row in inputs})


def validate(root, trained, experimental=False):
    style = root / "style-validation"
    cal = style / "objective-flow-calibration"
    previous = read(style / "1113-feedback-exchange" / "rough-cut.json")
    base = read(style / "1113-flow-protected" / "rough-cut.json")
    features = read(style / "features" / "features-1113.json")
    source = Path(features["video"]).resolve()
    training = trained.get("training") or read(cal / "scene-model.json")["training"]
    if source != Path(trained["holdout"]).resolve() or source in {
        Path(row["video"]).resolve() for row in training
    }:
        raise ValueError("검증 원본이 학습과 분리되지 않았습니다.")
    audio = read(root / "full-first-pass" / "1113-full" / "audio-features-full.json")
    hud = read(cal / "hud-1113.json")
    stage = prepare(read(cal / "budget-model.json"), features, audio, base)
    enhance_inputs(stage, base["flow_bridges"], features, read(cal / "donor-protection-model.json")["config"])
    zones, hard = stage["zones"], stage["hard"]
    protected = merge_intervals(stage["protected"] + [move["scene"] for move in base["budget_exchanges"]])
    before = previous["keep_for_first_pass"]
    scene_rows, local_rows = [], []
    for start, end in zones:
        windows = make_features(features, audio, start, end)
        scene_rows.extend(scene_vectors(windows, hud))
        local_rows.extend((a, b, row["context_audio"]) for a, b, row in windows)
    config = trained["proposal_policy"]["config"]
    scores = score_sources(stage["scored"], scene_rows, local_rows, trained["weights"],
                           trained["local_weights"], config["mix"], config["local_mix"])
    proposals, available, review = [], [], []
    for a, b in zones:
        zone = [[a, b]]
        candidates = ranked_candidates(intersection(zone, before), zone, hard,
                                       [row for row in scores if row[0] < b and row[1] > a], config)
        available.extend([[start, end] for _, start, end in candidates])
        for score, start, end in diverse_candidates(candidates):
            proposals.append(dict(start_seconds=start, end_seconds=end, model_score=round(score, 6),
                                  match_start=a))
            review.append(dict(start_seconds=start, end_seconds=end, model_score=score,
                               signs=["independent_scene"], chat_events=[]))
    after, moves = before, []
    if trained["selected"] or experimental:
        after, moves = exchange(before, zones, hard, protected, scores, config)
    signals = previous["signals"]
    omitted = subtract_intervals(zones, after)
    plan = {**previous, "scope_kind": "full_source_independent_scenes", "independent_exchanges": moves,
            "keep_for_first_pass": after, "signals": {**signals, "style_omitted": omitted},
            "exclusion_candidates": sorted(omitted + signals["loss"] + signals["cancelled"] + signals["outside_match"]),
            "high_priority_review": previous["high_priority_review"] + review}
    if abs(interval_seconds(before) - interval_seconds(after)) > 1e-5 or intersection(after, hard):
        raise ValueError("검증 컷의 길이 또는 제외 규칙이 달라졌습니다.")
    if intersection(subtract_intervals(before, after), protected):
        raise ValueError("보호 장면이 빠졌습니다.")

    # Validation labels are loaded only after scoring, candidate selection and exchange.
    report = compare(previous, plan)
    manual, _ = capcut_intervals(Path(previous["capcut_comparison"]["draft"]), previous["video"], previous["scope"])
    misses = subtract_intervals(intersection(zones, manual), before)
    def describe(spans):
        return [dict(start_seconds=a, end_seconds=b, duration_seconds=round(b - a, 6),
                     manual_overlap_seconds=interval_seconds(intersection([[a, b]], manual))) for a, b in spans]

    report.update(labels=trained["labels"], selected=trained["selected"], experimental=experimental,
                  calibration=trained["proposal_policy"], proposal_config=config,
                  shortlist_count=len(proposals), candidates=sorted(proposals, key=lambda row: -row["model_score"]),
                  previously_missed_candidate_seconds=interval_seconds(intersection(misses, merge_intervals(available))),
                  previously_missed_shortlist_seconds=interval_seconds(intersection(
                      misses, merge_intervals((row["start_seconds"], row["end_seconds"]) for row in proposals))),
                  missed_with_candidates=describe(intersection(misses, merge_intervals(available))),
                  added=describe(subtract_intervals(after, before)),
                  removed=describe(subtract_intervals(before, after)), exchanges=moves)
    return plan, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("calibrate", "validate"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experimental", action="store_true")
    parser.add_argument("--extra-training", action="append", type=Path, default=[])
    args = parser.parse_args()
    model_path = args.output / "independent-model.json"
    if args.command == "calibrate":
        write(model_path, calibrate(args.root / "style-validation", args.extra_training))
    else:
        plan, report = validate(args.root, read(model_path), args.experimental)
        destination = args.output / "experiment" if args.experimental else args.output
        write(destination / "rough-cut.json", plan)
        write(destination / "comparison.json", report)


if __name__ == "__main__":
    main()
