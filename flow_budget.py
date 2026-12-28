"""Rebalance whole combat flows under the existing time budget."""

import argparse
from bisect import bisect_right
from itertools import product
from pathlib import Path
import statistics

from capcut_parser import merge_intervals
from cut_gaps import subtract_intervals
from edit_benchmark import capcut_intervals, overlap_metrics
from highlight_candidates import intersection, interval_seconds
from match_first_pass import ELIGIBLE
from objective_flow import eligible_game, select_flow
from style_model import fit, read, write
from style_refine import (add_context, allocate, join_source, laughter_windows, make_features,
                          project_samples, score_windows, training_weights)

MAX_REPLACED_FRACTION = .05
MIN_CLIP_SECONDS = 5.
TRIM_STEP_SECONDS = 5.
MODES = ("bridge", "scene")
CONTINUITY_BONUSES = (.06, .14, .24)
MARGINS = (0., .08)


def bounds(row):
    return [row["start_seconds"], row["end_seconds"]]


class Scores:
    def __init__(self, scored):
        self.scored = sorted(scored)
        self.ends = [end for _, end, _ in self.scored]

    def mean(self, spans):
        mass = duration = 0.
        for left, right in spans:
            first = bisect_right(self.ends, left)
            for index in range(first, len(self.scored)):
                start, end, value = self.scored[index]
                if start >= right:
                    break
                seconds = min(end, right) - max(left, start)
                duration += seconds
                mass += value * seconds
        return mass / duration if duration else 0.


def grouped_candidates(edges):
    return [{"start_seconds": start, "end_seconds": end}
            for start, end in merge_intervals((e["scene_start"], e["scene_end"]) for e in edges)]


def trim_choices(clips, zones, protected, scored, remaining):
    options = []
    available = subtract_intervals(zones, protected)
    for start, end in clips:
        length = end - start
        if length < MIN_CLIP_SECONDS and length <= remaining + 1e-6:
            whole = [[start, end]]
            if intersection(whole, available) == whole:
                options.append((scored.mean(whole), whole[0]))
            continue
        step = min(TRIM_STEP_SECONDS, remaining, length - MIN_CLIP_SECONDS)
        if step <= 1e-6:
            continue
        for boundary, is_left in ((start, True), (end, False)):
            candidate = ([[start, round(start + step, 6)]] if is_left
                         else [[round(end - step, 6), end]])
            edge = [part for part in intersection(candidate, available)
                    if abs((part[0] if is_left else part[1]) - boundary) <= 1e-6]
            if edge:
                options.append((scored.mean(edge), edge[0]))
    return options


def buy_duration(clips, zones, protected, scored, cost):
    """Trim low-scoring clip edges without splitting existing clips."""
    removed = []
    current = clips
    while cost > 1e-6:
        choices = trim_choices(current, zones, protected, scored, cost)
        if not choices:
            return None
        _, section = min(choices, key=lambda choice: (choice[0], -(choice[1][1] - choice[1][0]),
                                                     choice[1][0]))
        removed.append(section)
        current = subtract_intervals(current, [section])
        cost = round(cost - interval_seconds([section]), 6)
    return merge_intervals(removed)


def proposals(kept, edges, mode):
    candidates = grouped_candidates(edges)
    if mode == "bridge":
        candidates = [{"start_seconds": e["scene_start"], "end_seconds": e["scene_end"],
                       "gap": [e["start"], e["end"]]} for e in edges]
    for scene in candidates:
        target = [scene.get("gap", bounds(scene))]
        extra = subtract_intervals(target, kept)
        if interval_seconds(extra) >= 2:
            yield scene, extra


def rebalance(kept, zones, edges, hard, protected, scored, config):
    scored = Scores(scored)
    total = interval_seconds(kept)
    budget = config["fraction"] * total
    original = kept
    exchanged = []
    discarded = []
    # Donors only come from the original crop. Inserted/protected context stays intact.
    protected = merge_intervals(protected)
    while budget >= 2:
        options = []
        blocked = merge_intervals(hard + discarded)
        for scene, addition in proposals(kept, edges, config["mode"]):
            length = interval_seconds(addition)
            if length > budget + 1e-6 or intersection([bounds(scene)], blocked):
                continue
            keep_scene = merge_intervals(protected + [bounds(scene)])
            removals = buy_duration(kept, intersection(original, zones), keep_scene, scored, length)
            if removals is None:
                continue
            added_score = scored.mean(addition)
            trimmed_score = scored.mean(removals)
            gain = added_score + config["continuity_bonus"] - trimmed_score
            if gain > config["margin"]:
                options.append((gain * length, gain, scene, addition, removals))
        if not options:
            break
        _, gain, scene, addition, removals = max(options, key=lambda option: option[0])
        kept = merge_intervals(subtract_intervals(kept, removals) + addition)
        protected = merge_intervals(protected + [bounds(scene)])
        budget -= interval_seconds(addition)
        discarded += removals
        exchanged.append(dict(scene=bounds(scene), added=addition, removed=removals,
                              estimated_gain=round(gain, 5)))
    if abs(interval_seconds(kept) - total) > 1e-5:
        raise ValueError("교체 전후 길이가 동일하지 않습니다.")
    if intersection(merge_intervals(discarded), protected):
        raise ValueError("교체 과정에서 보호 구간이 잘렸습니다.")
    return kept, exchanged


def prepared_training_fold(held, others, source_data, flow):
    old_model = fit(list(training_weights(others, "frame")), .035)
    model = fit(list(training_weights(others, "context")), .035)
    quota = statistics.fmean(interval_seconds(g["manual"]) / (g["end"] - g["start"])
                             for project in others for g in project["games"])
    features, marks = source_data[held["id"]]
    edges, kept, scores, zones, protected = [], [], [], [], []
    for number, game in enumerate(held["games"], 1):
        start, end = game["start"], game["end"]
        scope = [[start, end]]
        zones.extend(scope)
        ranked = score_windows(game["windows"], model, "context", 1)
        scores.extend(ranked)
        initial = allocate(score_windows(game["windows"], old_model, "frame", 1),
                           scope, [], quota * (end - start))
        reaction = add_context(ranked, scope, initial, game["audio"],
                               .03 * interval_seconds(initial), "reaction_only")
        prior = merge_intervals(initial + reaction)
        kept.extend(prior)
        protected.extend(intersection(prior, laughter_windows(game["audio"])))
        edges.extend({**edge, "match": number} for edge in eligible_game(
            features, prior, [], marks, start, end, flow["review_gap_seconds"]))
    flow_added = [[row["start"], row["end"]] for row in select_flow(
        edges, interval_seconds(kept) * flow["budget_fraction"], flow["max_gap_seconds"],
        flow["profile"], flow["long_profile"], flow["long_count"])]
    kept = merge_intervals(kept + flow_added)
    return dict(kept=kept, zones=zones, edges=edges, hard=[],
                protected=merge_intervals(protected + flow_added), scored=scores)


def train(manifest_path, flow):
    projects = project_samples(manifest_path)
    manifest = read(manifest_path)
    sources = {row["id"]: (read(Path(row["features"])), read(Path(row["hud"]))) for row in manifest}
    folds = []
    for held in projects:
        others = [project for project in projects if project is not held]
        inputs = prepared_training_fold(held, others, sources, flow)
        manual = merge_intervals(span for g in held["games"] for span in g["manual"])
        baseline = interval_seconds(intersection(inputs["kept"], manual))
        variants = {}
        for mode, bonus, margin in product(MODES, CONTINUITY_BONUSES, MARGINS):
            config = dict(mode=mode, continuity_bonus=bonus, margin=margin,
                          fraction=MAX_REPLACED_FRACTION)
            plan, changes = rebalance(**inputs, config=config)
            variants[f"{mode}:{bonus}:{margin}"] = dict(delta_manual_seconds=round(
                interval_seconds(intersection(plan, manual)) - baseline, 6), swaps=len(changes))
        folds.append(dict(project=held["id"], results=variants))
    combined = {key: sum(fold["results"][key]["delta_manual_seconds"] for fold in folds)
                for key in folds[0]["results"]}
    best = max(combined, key=combined.get)
    mode, bonus, margin = best.split(":")
    return dict(config=dict(mode=mode, continuity_bonus=float(bonus), margin=float(margin),
                            fraction=MAX_REPLACED_FRACTION),
                trained_projects=[dict(id=p["id"],video=p["video"]) for p in projects],
                weights=fit(list(training_weights(projects,"context")), .035),
                training_delta=combined, folds=folds)


def prioritize(kept, zones, scene, hard, protected, scored, fraction=MAX_REPLACED_FRACTION):
    extra = subtract_intervals([scene], kept)
    cost = interval_seconds(extra)
    if not extra:
        return kept, []
    if intersection([scene], hard):
        raise ValueError("선택 구간에 패배·대기 등 제외 조건이 있습니다.")
    if cost > interval_seconds(kept) * fraction:
        raise ValueError("선택 장면의 추가 분량이 교체 한도를 넘습니다.")
    guarded = merge_intervals(protected + [scene])
    removed = buy_duration(kept, zones, guarded, Scores(scored), cost)
    if removed is None:
        raise ValueError("보호 구간을 지키면서 덜어낼 분량이 부족합니다.")
    plan = merge_intervals(subtract_intervals(kept, removed) + extra)
    if abs(interval_seconds(plan) - interval_seconds(kept)) > 1e-5:
        raise ValueError("교체 전후 길이가 동일하지 않습니다.")
    return plan, [dict(scene=scene, added=extra, removed=removed)]


def prepare(model, features, audio, baseline):
    join_source(features, audio)
    source = Path(features["video"]).resolve()
    if source in {Path(p["video"]).resolve() for p in model["trained_projects"]}:
        raise ValueError("학습 영상을 검증에 사용할 수 없습니다.")
    if source != Path(baseline["video"]).resolve() or baseline["scope"] != [[0, features["duration_seconds"]]]:
        raise ValueError("같은 원본의 전체 분석 결과가 필요합니다.")
    zones = [[game["start_time"],game["end_time"]] for game in baseline["matches"]
             if game["result"] in ELIGIBLE]
    scored = [row for start,end in zones for row in score_windows(
        make_features(features,audio,start,end),model["weights"],"context",1)]
    signals=baseline["signals"]
    hard=merge_intervals(signals["loss"]+signals["cancelled"]+signals["outside_match"]+
                         intersection(signals["death_wait"],merge_intervals(baseline["exclusion_candidates"])))
    protected=merge_intervals(baseline["flow_added"]+[
        span for name,ranges in signals["review"].items()
        if name in {"laughter","match_result","overtime","team_wipe","round_transition","off_game_reaction"}
        for span in ranges
    ])
    return dict(video=str(source), zones=zones, hard=hard, protected=protected, scored=scored,
                fraction=model["config"]["fraction"])


def apply(model, features, audio, baseline, priority_at=None):
    ready = prepare(model, features, audio, baseline)
    zones, hard, protected, scored = (ready[key] for key in ("zones","hard","protected","scored"))
    prior = baseline["keep_for_first_pass"]
    signals = baseline["signals"]
    if priority_at is None:
        new, exchanges = rebalance(prior, zones, baseline["flow_bridges"], hard, protected, scored,
                                   model["config"])
    else:
        scene = next((bounds(row) for row in baseline["flow_candidates"]
                      if row["start_seconds"] <= priority_at < row["end_seconds"]), None)
        if scene is None:
            raise ValueError("해당 원본 시각에 연속 교전 후보가 없습니다.")
        new, exchanges = prioritize(prior, zones, scene, hard, protected, scored)
    omitted=subtract_intervals(zones,new)
    return {**baseline,"scope_kind":"full_source_flow_budget",
            "budget_mode": "manual_priority" if priority_at is not None else "automatic",
            "keep_for_first_pass":new,
            "signals":{**signals,"style_omitted":omitted},
            "exclusion_candidates":sorted(omitted+signals["loss"]+signals["cancelled"]+signals["outside_match"]),
            "budget_exchanges":exchanges,
            "budget_seconds":interval_seconds(prior)}


def compare(baseline, plan, previous_compare):
    manual,_=capcut_intervals(Path(baseline["capcut_comparison"]["draft"]),
                             baseline["video"],baseline["scope"])
    games=[[game["start_time"],game["end_time"]] for game in baseline["matches"]
           if intersection([[game["start_time"],game["end_time"]]],manual)]
    old,new=baseline["keep_for_first_pass"],plan["keep_for_first_pass"]
    added,removed=subtract_intervals(new,old),subtract_intervals(old,new)
    misses=[]
    for row in previous_compare["original_missed"]:
        scope=[[row["start"],row["end"]]]
        misses.append(dict(start=row["start"],end=row["end"],match=row["match"],
                           previous_missed_seconds=interval_seconds(subtract_intervals(scope,old)),
                           new_missed_seconds=interval_seconds(subtract_intervals(scope,new)),
                           added=intersection(scope,added),removed=intersection(scope,removed)))
    return dict(old_length=interval_seconds(old),new_length=interval_seconds(new),
                swaps=len(plan["budget_exchanges"]), added_seconds=interval_seconds(added),
                removed_seconds=interval_seconds(removed),
                old=overlap_metrics(games,old,manual),new=overlap_metrics(games,new,manual),
                added_manual_seconds=interval_seconds(intersection(games,intersection(added,manual))),
                removed_manual_seconds=interval_seconds(intersection(games,intersection(removed,manual))),
                loss_seconds_remaining=interval_seconds(intersection(new,plan["signals"]["loss"])),
                wait_seconds_remaining=interval_seconds(intersection(new,plan["signals"]["outside_match"])),
                tracked_misses=misses)


def main():
    parser=argparse.ArgumentParser()
    cmds=parser.add_subparsers(dest="command",required=True)
    for command,args in (("train",("manifest","flow","output")),
                         ("prepare",("model","features","audio","base","output")),
                         ("apply",("model","features","audio","base","comparison","output"))):
        sub=cmds.add_parser(command)
        for name in args:
            sub.add_argument("--"+name,type=Path,required=True)
        if command=="apply":
            sub.add_argument("--priority-at",type=float,help="길이를 유지하며 살릴 흐름의 원본 시각(초)")
    args=parser.parse_args()
    if args.command=="train":
        write(args.output,train(args.manifest,read(args.flow)))
    elif args.command=="prepare":
        write(args.output,prepare(read(args.model),read(args.features),read(args.audio),read(args.base)))
    else:
        base=read(args.base)
        plan=apply(read(args.model),read(args.features),read(args.audio),base,args.priority_at)
        write(args.output/"rough-cut.json",plan)
        write(args.output/"comparison.json",compare(base,plan,read(args.comparison)))


if __name__=="__main__":
    main()
