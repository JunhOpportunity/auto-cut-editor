"""Calibrate fixed-length exchanges on reviewed labels, then evaluate on a separate source."""

import argparse
from bisect import bisect_left
from itertools import product
from pathlib import Path

from capcut_parser import merge_intervals
from cut_gaps import subtract_intervals
from edit_benchmark import capcut_intervals
from flow_budget import Scores, buy_duration, prepare
from highlight_candidates import intersection, interval_seconds
from match_first_pass import ELIGIBLE
from protect_flow import enhance_inputs
from scene_feedback import LABEL_PENALTY, reviewed_ranges, supervised_windows
from scene_rank import compare, notes_for_source, raw_rank, scene_vectors
from style_model import fit, probability, read, write
from style_refine import join_source, laughter_windows, make_features, score_windows

MIN_ADDITION = 3.
CANDIDATE_LIMIT = 16
MIXES = (0., .35, .70, 1.)
MARGINS = (.04, .09, .14, .20)
SPAN_LIMITS = (5., 10., 20.)


def clip_candidates(available, scored, span_limit, min_seconds=MIN_ADDITION):
    """Generate complete short spans inside omitted gameplay, including gap edges."""
    grid = sorted({time for a, b, _ in scored for time in (a, b)})
    for start, end in available:
        ticks = [start, *grid[bisect_left(grid, start):bisect_left(grid, end)], end]
        ticks = sorted(set(ticks))
        for index, left in enumerate(ticks[:-1]):
            for right in ticks[index + 1:]:
                length = right - left
                if length > span_limit + 1e-6:
                    break
                if length >= min_seconds:
                    yield left, right


def ranked_candidates(kept, zone, hard, rows, config):
    available = subtract_intervals(subtract_intervals(zone, kept), hard)
    spacing = config.get("spacing_seconds", 0.)
    if spacing:
        neighbours = merge_intervals((a - spacing, b + spacing) for a, b in kept)
        available = subtract_intervals(available, neighbours)
    starts, ends = {a for a, _ in kept}, {b for _, b in kept}
    scores = Scores(rows)
    choices = [(scores.mean([[a, b]]), a, b) for a, b in clip_candidates(
        available, rows, config["span_seconds"], config.get("min_seconds", MIN_ADDITION))
        if not config["connected"] or a in ends or b in starts]
    return sorted(choices, key=lambda row: (-row[0], row[2] - row[1], row[1]))


def diverse_candidates(choices):
    selected = []
    for score, a, b in choices:
        if any(max(0., min(b, right) - max(a, left)) >= .70 * min(b - a, right - left)
               for _, left, right in selected):
            continue
        selected.append((score, a, b))
        if len(selected) == CANDIDATE_LIMIT:
            break
    return selected


def exchange_game(kept, zone, hard, protected, rows, config):
    scores = Scores(rows)
    original = kept
    remaining = interval_seconds(original) * config["fraction"]
    choices = ranked_candidates(original, zone, hard, rows, config)
    spent = []
    moves = []
    while remaining >= config.get("min_seconds", MIN_ADDITION):
        legal = [(score, a, b) for score, a, b in choices
                 if b - a <= remaining + 1e-6 and not intersection([[a, b]], spent)]
        options = []
        shortlist = diverse_candidates(legal) if config.get("diverse") else legal[:CANDIDATE_LIMIT]
        for score, a, b in shortlist:
            recipient = merge_intervals(protected + spent + [[a, b]])
            donors = buy_duration(kept, original, recipient, scores, b - a)
            if donors is None:
                continue
            gain = score - scores.mean(donors)
            if gain > config["margin"]:
                options.append((gain * (b - a) ** .5, gain, a, b, donors))
        if not options:
            break
        _, gain, a, b, donors = max(options, key=lambda row: (row[0], -row[2], row[3]))
        addition = [[a, b]]
        kept = merge_intervals(subtract_intervals(kept, donors) + addition)
        spent = merge_intervals(spent + addition)
        remaining -= b - a
        moves.append(dict(added=addition, removed=donors, gain=round(gain, 6)))
    if abs(interval_seconds(original) - interval_seconds(kept)) > 1e-5:
        raise ValueError("교체 전후의 경기별 길이가 달라졌습니다.")
    if intersection(subtract_intervals(original, kept), protected):
        raise ValueError("보호 구간이 잘렸습니다.")
    return kept, moves


def exchange(kept, zones, hard, protected, scores, config):
    result = subtract_intervals(kept, zones)
    moves = []
    for a, b in zones:
        zone = [[a, b]]
        old = intersection(kept, zone)
        rows = [row for row in scores if row[0] < b and row[1] > a]
        new, swaps = exchange_game(old, zone, hard, protected, rows, config)
        result.extend(new)
        moves.extend(swaps)
    return merge_intervals(result), moves


def calibration_inputs(row, queue_dir, prior, donor):
    project = row["id"]
    features, audio, hud = (read(Path(row[key])) for key in ("features", "audio", "hud"))
    source = Path(features["video"]).resolve()
    sources = {item["project"]: Path(item["video"]).resolve() for item in prior["training"]}
    if source != sources.get(project, source) or source == Path(prior["holdout"]).resolve():
        raise ValueError("교체 기준을 정할 학습 원본이 다릅니다.")
    join_source(features, audio)
    label_path = queue_dir / "review-decisions.json"
    if not label_path.is_file():
        raise ValueError(f"아직 저장한 검토 판정이 없습니다. {project}")
    label_file = read(label_path)
    queue_path = queue_dir / "rough-cut.json"
    queue = read(queue_path)
    if Path(queue["video"]).resolve() != source or Path(label_file["source_report"]).resolve() != queue_path.resolve():
        raise ValueError("학습 검토 대기열에 저장한 판정이 아닙니다.")
    labels = notes_for_source({"review_labels": str(label_path)}, source)
    if not labels:
        raise ValueError(f"교체 기준을 정할 판정이 없습니다. {project}")
    positive, negative = reviewed_ranges(labels)
    zones = [[game["start"], game["end"]] for game in row["matches"] if game["result"] in ELIGIBLE]
    scene_rows, base_scores, local_rows = [], [], []
    for a, b in zones:
        windows = make_features(features, audio, a, b)
        scene_rows.extend(scene_vectors(windows, hud))
        local_rows.extend((left, right, vector["context_audio"]) for left, right, vector in windows)
        base_scores.extend(score_windows(windows, donor["weights"], "context", 1))
    return dict(project=project, video=str(source), zones=zones, positive=positive, negative=negative,
                scene_rows=scene_rows, base_scores=base_scores, labels=len(labels),
                kept=intersection(zones, queue["model_kept"]),
                protected=laughter_windows(audio),
                local_rows=local_rows, training=list(supervised_windows(scene_rows, positive, negative)),
                local_training=list(supervised_windows(local_rows, positive, negative)))


def reviewed_gain(before, after, row):
    added, removed = subtract_intervals(after, before), subtract_intervals(before, after)
    positive, negative = row["positive"], row["negative"]
    # Undecided seconds contribute zero to setting selection.
    correct = interval_seconds(intersection(added, positive) + intersection(removed, negative))
    wrong = interval_seconds(intersection(removed, positive) + intersection(added, negative))
    return dict(delta=round(correct - wrong, 6), correct_seconds=correct, wrong_seconds=wrong,
                swapped_seconds=interval_seconds(added))


def blend_local(scores, local_scores):
    return [(a, b, .5 * (score + local)) for (a, b, score), (_, _, local)
            in zip(scores, local_scores, strict=True)]


def calibrate(style):
    cal = style / "objective-flow-calibration"
    prior, donor = read(cal / "scene-model.json"), read(cal / "budget-model.json")
    manifest = read(cal / "scene-training.json")
    if sorted(row["id"] for row in manifest) != ["0915", "1023"]:
        raise ValueError("1023·0915의 검토 판정만 사용할 수 있습니다.")
    inputs = [calibration_inputs(row, style / "scene-disagreement" / (row["id"] + "-feedback"),
                                 prior, donor) for row in manifest]
    trials = [dict(mix=mix, margin=margin, span_seconds=span, fraction=prior["fraction"],
                   local=local, connected=connected)
              for mix, margin, span, local, connected
              in product(MIXES, MARGINS, SPAN_LIMITS, (False, True), (False, True))]
    folds = {}
    for held in inputs:
        other = next(row for row in inputs if row is not held)
        weights = fit(other["training"], LABEL_PENALTY, prior=prior["weights"])
        by_mix = {mix: raw_rank(held["base_scores"], held["scene_rows"], weights, mix) for mix in MIXES}
        local_weights = fit(other["local_training"], .16)
        local_scores = [(a, b, probability(local_weights, vector)) for a, b, vector in held["local_rows"]]
        fold = []
        for config in trials:
            scores = by_mix[config["mix"]]
            if config["local"]:
                scores = blend_local(scores, local_scores)
            cut, _ = exchange(held["kept"], held["zones"], [], held["protected"], scores, config)
            fold.append(reviewed_gain(held["kept"], cut, held))
        folds[held["project"]] = fold
    summary = []
    for i, config in enumerate(trials):
        scores = {project: rows[i] for project, rows in folds.items()}
        summary.append(dict(config=config, folds=scores,
                            delta=round(sum(row["delta"] for row in scores.values()), 6),
                            swapped_seconds=sum(row["swapped_seconds"] for row in scores.values())))
    winner = max(summary, key=lambda row: (row["delta"], -row["swapped_seconds"]))
    if winner["delta"] <= 0:
        winner = dict(config=None, delta=0, folds={}, swapped_seconds=0)
    local_weights = fit([sample for row in inputs for sample in row["local_training"]], .16)
    return dict(selected=winner, trials=summary, holdout=prior["holdout"],
                local_weights=local_weights, labels={row["project"]: row["labels"] for row in inputs})


def old_gate(kept, zones, hard, protected, scores, bridges, fraction, margin):
    """Partition what the first legacy pass could consider into gate outcomes."""
    rank = Scores(scores)
    coverage = {key: [] for key in ("hard_block", "below_two_seconds", "budget",
                                     "donors", "margin", "passed")}
    for start, end in zones:
        zone = [[start, end]]
        old = intersection(zone, kept)
        local = [row for row in bridges if start <= row["scene_start"] < row["scene_end"] <= end]
        for edge in local:
            additions = subtract_intervals([[edge["start"], edge["end"]]], old)
            length = interval_seconds(additions)
            if length < 2:
                outcome = "below_two_seconds"
            elif length > fraction * interval_seconds(old) + 1e-6:
                outcome = "budget"
            elif intersection([[edge["scene_start"], edge["scene_end"]]], hard):
                outcome = "hard_block"
            else:
                guard = merge_intervals(protected + [[edge["scene_start"], edge["scene_end"]]])
                donors = buy_duration(old, zone, guard, rank, length)
                if donors is None:
                    outcome = "donors"
                else:
                    gain = rank.mean(additions) + .06 - rank.mean(donors)
                    outcome = "passed" if gain > margin else "margin"
            coverage[outcome].extend(additions)
    return {key: merge_intervals(spans) for key, spans in coverage.items()}


def validate(root, calibration):
    style = root / "style-validation"
    cal = style / "objective-flow-calibration"
    base = read(style / "1113-flow-protected" / "rough-cut.json")
    previous = read(style / "1113-scene-feedback" / "rough-cut.json")
    rank_model = read(style / "1113-scene-feedback" / "scene-model.json")
    features = read(style / "features" / "features-1113.json")
    source = Path(features["video"]).resolve()
    if source != Path(calibration["holdout"]).resolve() or source in {
        Path(row["video"]).resolve() for row in rank_model["training"]
    }:
        raise ValueError("학습과 분리한 1113 원본이 필요합니다.")
    audio = read(root / "full-first-pass" / "1113-full" / "audio-features-full.json")
    hud = read(cal / "hud-1113.json")
    stage = prepare(read(cal / "budget-model.json"), features, audio, base)
    enhance_inputs(stage, base["flow_bridges"], features, read(cal / "donor-protection-model.json")["config"])
    guard = merge_intervals(stage["protected"] + [move["scene"] for move in base["budget_exchanges"]])
    zones = stage["zones"]
    scenes = [row for a, b in zones for row in scene_vectors(make_features(features, audio, a, b), hud)]
    before = previous["keep_for_first_pass"]
    config = calibration["selected"]["config"]
    if config is None:
        after, moves = before, []
    else:
        scores = raw_rank(stage["scored"], scenes, rank_model["weights"], config["mix"])
        if config["local"]:
            weights = calibration["local_weights"]
            local = [(a, b, probability(weights, vectors["context_audio"]))
                     for start, end in zones for a, b, vectors in make_features(features, audio, start, end)]
            scores = blend_local(scores, local)
        after, moves = exchange(before, zones, stage["hard"], guard, scores, config)
    omitted = subtract_intervals(zones, after)
    signals = previous["signals"]
    plan = {**previous, "scope_kind": "full_source_feedback_exchange", "feedback_exchanges": moves,
            "keep_for_first_pass": after, "signals": {**signals, "style_omitted": omitted},
            "exclusion_candidates": sorted(omitted + signals["loss"] + signals["cancelled"] + signals["outside_match"])}

    # Read manual 1113 decisions only after both the policy and the generated cut are fixed.
    report = compare(previous, plan)
    manual, _ = capcut_intervals(Path(previous["capcut_comparison"]["draft"]), previous["video"], previous["scope"])
    old_mix, old_margin, _ = map(float, rank_model["experiment"].split(":"))
    old_scores = raw_rank(stage["scored"], scenes, rank_model["weights"], old_mix)
    coverage = old_gate(base["keep_for_first_pass"], zones, stage["hard"], guard, old_scores,
                        base["flow_bridges"], rank_model["fraction"], old_margin)
    missed = subtract_intervals(intersection(manual, zones), before)
    remaining = missed
    reasons = {}
    for reason in ("passed", "margin", "donors", "budget", "hard_block", "below_two_seconds"):
        reasons[reason] = intersection(remaining, coverage[reason])
        remaining = subtract_intervals(remaining, coverage[reason])
    reasons["outside_legacy_bridge_gaps"] = remaining

    def changes(spans):
        return [{"start_seconds": a, "end_seconds": b, "duration_seconds": round(b - a, 6),
                 "manual_overlap_seconds": interval_seconds(intersection([[a, b]], manual))}
                for a, b in spans]

    report.update(policy=config, calibration=calibration["selected"], label_counts=calibration["labels"],
                  first_pass_legacy_gate_missed_seconds={
                      reason: interval_seconds(spans) for reason, spans in reasons.items()},
                  first_pass_legacy_gate_missed_ranges={reason: changes(spans) for reason, spans in reasons.items()},
                  replaced_scenes=moves, added=changes(subtract_intervals(after, before)),
                  removed=changes(subtract_intervals(before, after)))
    if abs(sum(report["first_pass_legacy_gate_missed_seconds"].values()) - report["old"]["manual_only_seconds"]) > 1e-5:
        raise ValueError("기존 누락 원인의 합계가 수동 편집 누락 시간과 다릅니다.")
    if abs(report["previous_total_seconds"] - report["ranked_total_seconds"]) > 1e-5:
        raise ValueError("검증 컷의 전체 길이가 달라졌습니다.")
    if report["loss_seconds"] or report["wait_seconds"] or intersection(after, stage["hard"]):
        raise ValueError("검증 컷에 제외 대상이 포함됐습니다.")
    return plan, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("calibrate", "validate"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    calibration = args.output / "calibration.json"
    if args.command == "calibrate":
        write(calibration, calibrate(args.root / "style-validation"))
    else:
        plan, report = validate(args.root, read(calibration))
        write(args.output / "rough-cut.json", plan)
        write(args.output / "comparison.json", report)


if __name__ == "__main__":
    main()
