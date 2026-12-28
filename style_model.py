"""Learn within-game cut preferences from manually edited CapCut projects."""

import argparse
from bisect import bisect_left, bisect_right
import json
import math
from pathlib import Path
import statistics

from capcut_export import export_capcut
from capcut_parser import merge_intervals
from cut_gaps import subtract_intervals
from edit_benchmark import capcut_intervals, overlap_metrics
from highlight_candidates import intersection, interval_seconds
from match_first_pass import ELIGIBLE
from review_server import load_projects, read_decisions


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    from main import write_json
    write_json(path, data)


def examples(data, start, end):
    relevant = [row for row in data["windows"] if row[0] < end and row[1] > start]
    if len(relevant) < 3:
        raise ValueError("경기에 원본 영상 및 음향 특징이 충분하지 않습니다.")
    bounds = [[max(start, a), min(end, b)] for a, b, *features in relevant]
    if abs(interval_seconds(merge_intervals(bounds)) - (end - start)) > .1:
        raise ValueError("경기 전체의 원본 특징이 필요합니다.")
    columns = list(zip(*(row[2:] for row in relevant)))
    ranks = []
    for col in columns:
        sorted_values = sorted(col)
        ranks.append([(bisect_left(sorted_values, v) + bisect_right(sorted_values, v))
                      / (2 * len(col)) for v in col])
    for index, (start_time, end_time) in enumerate(bounds):
        position = ((start_time + end_time) / 2 - start) / (end - start)
        values = [(rank[index] - 0.5) * 2 for rank in ranks]
        previous = [rank[max(0, index - 1)] for rank in ranks]
        following = [rank[min(index + 1, len(bounds) - 1)] for rank in ranks]
        context = [a + b - 1 for a, b in zip(previous, following)]
        yield start_time, end_time, [1., *values, *context, position, position * position]


def probability(weights, features):
    score = sum(a * b for a, b in zip(weights, features, strict=True))
    return 1 / (1 + math.exp(-max(-30, min(30, score))))


def fit(rows, penalty, *, prior=None):
    anchor = [0.] * len(rows[0][0]) if prior is None else prior
    weights = list(anchor)
    total = sum(weight for _, _, weight in rows)
    for epoch in range(400):
        grad = [0.] * len(weights)
        for x, y, weight in rows:
            residual = (probability(weights, x) - y) * weight
            for j, value in enumerate(x):
                grad[j] += residual * value
        step = .8 / (1 + .003 * epoch)
        for j in range(len(weights)):
            weights[j] -= step * (grad[j] / total + (penalty * (weights[j] - anchor[j]) if j or prior is not None else 0))
    return weights


def loss(weights, rows):
    total = sum(weight for _, _, weight in rows)
    result = 0
    for x, y, weight in rows:
        p = probability(weights, x)
        result -= weight * (y * math.log(p) + (1 - y) * math.log1p(-p))
    return result / total


def games_from_training(path):
    manifest = read(path)
    by_video = {}
    feature_names = None
    for project in manifest:
        features = read(Path(project["features"]))
        if Path(features["video"]).resolve() in by_video:
            raise ValueError("학습 영상이 중복되었습니다.")
        if feature_names is not None and feature_names != features["names"]:
            raise ValueError("학습 특징 항목이 서로 다릅니다.")
        feature_names = features["names"]
        manual, _ = capcut_intervals(Path(project["draft"]), features["video"], [[0, features["duration_seconds"]]])
        rows, stats = [], []
        last = 0
        for game in project["matches"]:
            start, end = game["start"], game["end"]
            if not last <= start < end <= features["duration_seconds"]:
                raise ValueError("학습 경기의 원본 시간 범위가 잘못됐습니다.")
            last = end
            chosen = intersection([[start, end]], manual)
            if not chosen:
                continue
            for left, right, x in examples(features, start, end):
                duration = right - left
                fraction = interval_seconds(intersection([[left, right]], chosen)) / duration
                rows.append((x, max(0, min(1, fraction)), duration))
            stats.append({**game, "retained_seconds": interval_seconds(chosen),
                          "retained_fraction": interval_seconds(chosen) / (end - start)})
        if not rows:
            raise ValueError(f"수동 편집이 경기 안에서 사용한 구간이 없습니다. {project['id']}")
        total = sum(weight for _, _, weight in rows)
        weighted = [(x, y, weight / total) for x, y, weight in rows]
        by_video[Path(features["video"]).resolve()] = (weighted, dict(project=project["id"],
            video=features["video"], matches=stats, rows=len(rows)))
    return by_video, feature_names


def train(path):
    games, names = games_from_training(path)
    if len(games) < 2:
        raise ValueError("선택한 모델을 영상 단위로 교차 검증하려면 학습 영상 2개 이상이 필요합니다.")
    scores = []
    for penalty in (.01, .035, .1):
        folds = []
        for held_out, (valid, _) in games.items():
            training = [row for name, (rows, _) in games.items() if name != held_out for row in rows]
            folds.append(loss(fit(training, penalty), valid))
        scores.append((statistics.fmean(folds), penalty))
    score, penalty = min(scores)
    weights = fit([row for rows, _ in games.values() for row in rows], penalty)
    learned_fraction = statistics.fmean(
        statistics.fmean(m["retained_fraction"] for m in meta["matches"]) for _, meta in games.values())
    return dict(type="regularized_logistic_ranker", features=names, weights=weights, penalty=penalty,
                cross_validation_log_loss=score, per_match_fraction=learned_fraction,
                training=[meta for _, meta in games.values()])


def select_game(model, data, start, end):
    features = list(examples(data, start, end))
    scores = [probability(model["weights"], x) for _, _, x in features]
    smooth = [(scores[max(0, index-1)] + 2*p + scores[min(index+1, len(scores)-1)]) / 4
              for index, p in enumerate(scores)]
    ranked = sorted(zip(features, smooth, strict=True), key=lambda row: -row[1])
    selected = []
    budget = (end - start) * model["per_match_fraction"]
    for (left, right, _), _score in ranked:
        if budget <= 0:
            break
        selected.append([left, right])
        budget -= right - left
    return merge_intervals(selected), [
        {"start_seconds": a, "end_seconds": b, "score": round(p, 5)}
        for (a, b, _), p in zip(features, smooth, strict=True)
    ]


def apply_model(model, data, baseline):
    full_video = Path(data["video"]).resolve()
    if full_video in {Path(row["video"]).resolve() for row in model["training"]}:
        raise ValueError("학습에 사용한 영상은 홀드아웃 영상으로 적용할 수 없습니다.")
    if full_video != Path(baseline["video"]).resolve() or data["names"] != model["features"]:
        raise ValueError("모델, 원본 특징과 1차 컷 입력이 서로 일치하지 않습니다.")
    whole = baseline["scope"]
    if whole != [[0, data["duration_seconds"]]] or interval_seconds(merge_intervals(
        (row[0], row[1]) for row in data["windows"]
    )) != data["duration_seconds"]:
        raise ValueError("원본 끝까지 모두 계산한 입력이 필요합니다.")
    signals = baseline["signals"]
    selected, windows, games = [], [], []
    for game in baseline["matches"]:
        start, end = game["start_time"], game["end_time"]
        picked, scores = select_game(model, data, start, end)
        if game["result"] in ELIGIBLE:
            games.append([start, end])
            selected.extend([max(start, a - 1.25), min(end, b + .9)] for a,b in picked)
        windows.extend({**row, "match_id": game["match_id"], "result": game["result"]} for row in scores)
    # Preserve verified results and overtime, including baseline post-result frames.
    anchors = [span for key in ("match_result", "overtime", "team_wipe")
               for span in signals["review"].get(key, [])]
    kept = merge_intervals(selected + anchors + signals.get("off_game_kept", []))
    waiting_without_protection = intersection(
        signals["death_wait"], merge_intervals(baseline["exclusion_candidates"]))
    hard = merge_intervals(signals["loss"] + signals["cancelled"] + signals["outside_match"] +
                           waiting_without_protection)
    kept = subtract_intervals(kept, hard)
    omitted = subtract_intervals(games, kept)
    priority = []
    chosen_game = intersection(kept, games)
    for start, end in chosen_game:
        ranks = [w["score"] for w in windows if w["start_seconds"] < end and w["end_seconds"] > start]
        priority.append({"start_seconds": start, "end_seconds": end, "model_score": max(ranks, default=0),
                         "signs": ["style_selected"], "priority": "high", "chat_events": []})
    for start,end in signals.get("off_game_kept", []):
        priority.append({"start_seconds": start, "end_seconds": end, "model_score": None,
                         "signs": ["off_game_reaction"], "priority": "high", "chat_events": []})
    priority.sort(key=lambda row: row["start_seconds"])
    plan = {**baseline, "scope_kind": "full_source_style_ranker",
            "scope": whole, "exclusion_candidates": sorted(omitted + signals["loss"] +
                signals["cancelled"] + signals["outside_match"]),
            "keep_for_first_pass": kept, "high_priority_review": priority,
            "review_required_before_exclusion": [],
            "signals": {**signals, "style_omitted": omitted},
            "style": {"training_projects": [row["project"] for row in model["training"]],
                      "feature_windows": len(data["windows"]), "scored_game_windows": len(windows),
                      "planned_clips": len(kept), "per_match_fraction": model["per_match_fraction"],
                      "stop_after_twenty_minutes": False}}
    return plan, windows


def comparisons(plan, baseline, draft, export_path=None):
    source = plan["scope"]
    manual, manual_duration = capcut_intervals(draft, plan["video"], source)
    old = baseline["keep_for_first_pass"]
    new, timeline_duration = (capcut_intervals(export_path, plan["video"], source) if export_path
                              else (plan["keep_for_first_pass"], None))
    games = [[m["start_time"], m["end_time"]] for m in baseline["matches"]
             if intersection([[m["start_time"], m["end_time"]]], manual)]
    last = max([b for _, b in games] + [b for _, b in manual])
    tail = [[last, source[-1][1]]]
    new_in_tail = subtract_intervals(intersection(tail, new), old)
    return {"manual_timeline_seconds": manual_duration, "new_timeline_seconds": timeline_duration,
            "old_full": overlap_metrics(source, old, manual),
            "new_full": overlap_metrics(source, new, manual),
            "old_manual_games": overlap_metrics(games, old, manual),
            "new_manual_games": overlap_metrics(games, new, manual),
            "last_manual_source": last, "old_later_seconds": interval_seconds(intersection(tail, old)),
            "new_later_seconds": interval_seconds(intersection(tail, new)),
            "new_later_only_seconds": interval_seconds(new_in_tail), "new_later_only": new_in_tail,
            "later_recommendations": [row for row in plan["high_priority_review"] if row["start_seconds"] >= last],
            "loss_seconds_remaining": interval_seconds(intersection(new, plan["signals"]["loss"])),
            "outside_match_removed_seconds_remaining": interval_seconds(intersection(new, plan["signals"]["outside_match"]))}


def main():
    parser = argparse.ArgumentParser(description="사용자 수동 컷 스타일 학습과 별도 원본 검증")
    commands = parser.add_subparsers(dest="command", required=True)
    train_cmd = commands.add_parser("train")
    train_cmd.add_argument("--manifest", type=Path, required=True)
    train_cmd.add_argument("--output", type=Path, required=True)
    apply_cmd = commands.add_parser("apply")
    for name in ("model", "features", "baseline", "output"):
        apply_cmd.add_argument("--" + name, type=Path, required=True)
    apply_cmd.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        write(args.output, train(args.manifest))
        return
    baseline = read(args.baseline)
    planned, windows = apply_model(read(args.model), read(args.features), baseline)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "rough-cut.json"
    write(path, planned)
    write(args.output / "scores.json", windows)
    export_path = None
    if args.export:
        project = next(iter(load_projects(path).values()))
        result = export_capcut(project, read_decisions(project))
        export_path = Path(result["folder"]) / "draft_info.json"
        write(args.output / "capcut-export.json", result)
    write(args.output / "comparison.json", comparisons(planned, baseline,
          Path(baseline["capcut_comparison"]["draft"]), export_path))


if __name__ == "__main__":
    main()
