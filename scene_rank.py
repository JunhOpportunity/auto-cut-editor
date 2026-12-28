"""Learn a scene ranking from reviewed projects and compare cuts at fixed length."""

import argparse
from bisect import bisect_left
from itertools import product
from pathlib import Path
import statistics

from capcut_parser import merge_intervals
from cut_gaps import subtract_intervals
from edit_benchmark import capcut_intervals, overlap_metrics
from flow_budget import Scores, prepared_training_fold, rebalance
from highlight_candidates import intersection, interval_seconds
from match_first_pass import ELIGIBLE
from objective_flow import marked_fraction
from protect_flow import enhance_inputs, prepare as prepare_budget
from review_labels import chosen_ranges
from style_model import fit, probability, read, write
from style_refine import make_features, project_samples, score_windows

SCENE_WINDOW_SECONDS = (15., 30., 45.)
MIXES = (.35, .70)
MARGINS = (.02, .06, .10, .14)
MAX_TRANSFER = .05


def notes_for_source(project, source):
    notes_paths = project.get("review_labels") or []
    if isinstance(notes_paths, str):
        notes_paths = [notes_paths]
    by_span = {}
    for path in map(Path, notes_paths):
        if not path.is_file():
            continue
        document = read(path)
        labels = document.get("training_labels", document)
        if Path(labels["source_video"]).resolve() != Path(source).resolve():
            raise ValueError("검토 판정과 학습 원본이 다릅니다.")
        rows = labels.get("labels")
        if rows is None:
            rows = []
            for decision in document.get("decisions", {}).values():
                item = {"start": decision["start_seconds"], "end": decision["end_seconds"]}
                kept, removed = chosen_ranges(item, decision)
                rows.append({"original_seconds": [item["start"], item["end"]],
                             "kept": kept, "removed": removed,
                             "reviewed_at": decision.get("reviewed_at", "")})
        for label in rows:
            bounds = tuple(label["original_seconds"])
            previous = by_span.get(bounds, {})
            if label.get("reviewed_at", "") >= previous.get("reviewed_at", ""):
                by_span[bounds] = label
    return list(by_span.values())


def scene_vectors(windows, marks):
    """Describe complete candidate scenes without using manual boundaries."""
    starts = [row[0] for row in windows]
    end = windows[-1][1]
    for first, (left, _, _) in enumerate(windows):
        for span in SCENE_WINDOW_SECONDS:
            right = min(end, left + span)
            if right - left < 8:
                continue
            last = bisect_left(starts, right)
            parts = windows[first:last]
            vectors = [row[2]["context_audio"] for row in parts]
            averages = [statistics.fmean(column) for column in zip(*vectors, strict=True)]
            lead = vectors[0][1:9]
            tail = vectors[-1][1:9]
            journey = [b-a for a,b in zip(lead,tail,strict=True)]
            hud, progress = marked_fraction(marks, left, right)
            yield left, right, [*averages, *journey, hud, progress, (right-left)/45]


def candidates_for_match(game, marks):
    return list(scene_vectors(game["windows"], marks))


def feedback_target(manual, feedback, scope):
    target = merge_intervals(manual)
    for label in sorted(feedback, key=lambda row: row.get("reviewed_at", "")):
        kept = intersection(scope, label["kept"])
        removed = intersection(scope, label["removed"])
        target = merge_intervals(subtract_intervals(target, removed) + kept)
    return target


def scene_training(projects):
    samples = []
    for project in projects:
        all_rows = []
        for game in project["games"]:
            scope = [[game["start"], game["end"]]]
            target = feedback_target(game["manual"],project["feedback"],scope)
            for a,b,x in game["scenes"]:
                y = interval_seconds(intersection([[a,b]],target))/(b-a)
                all_rows.append((x,y,b-a))
        total=sum(row[2] for row in all_rows)
        samples.extend((x,y,w/total) for x,y,w in all_rows)
    return samples


def raw_rank(scored, scenes, weights, mix):
    probabilities = [(a,b,probability(weights,x)) for a,b,x in scenes]
    result = []
    for a,b,base in scored:
        center = (a+b)/2
        containing = [p for left,right,p in probabilities if left <= center < right]
        # Use the upper half so promising moments are not drowned out by long surrounding gaps.
        available = sorted(containing)[len(containing)//2:]
        context = statistics.fmean(available) if available else base
        result.append((a,b,base*(1-mix)+context*mix))
    return result


def within_games(previous, zones, edges, hard, protected, scored, config):
    """Optimize each game's ranking without shifting time between games."""
    outside = subtract_intervals(previous, zones)
    keeps = []
    exchanges = []
    for a,b in zones:
        scope = [[a,b]]
        base = intersection(previous,scope)
        if not base:
            continue
        options = [edge for edge in edges if a <= edge["scene_start"] < edge["scene_end"] <= b]
        rows = [row for row in scored if row[0]<b and row[1]>a]
        next_cut,moves = rebalance(base,scope,options,hard,protected,rows,config)
        keeps.extend(next_cut)
        exchanges.extend(moves)
    return merge_intervals(keeps+outside),exchanges


def scene_value_report(scored, scenes, manual):
    ranking=Scores(scored)
    pairs=[]
    for a,b,_ in scenes:
        duration=b-a
        overlap=interval_seconds(intersection([[a,b]],manual))/duration
        if overlap >= .7:
            pairs.append((ranking.mean([[a,b]]),True))
        elif overlap <= .2:
            pairs.append((ranking.mean([[a,b]]),False))
    pos=[s for s,positive in pairs if positive]
    neg=sorted(s for s,positive in pairs if not positive)
    from bisect import bisect_right
    wins=sum((bisect_left(neg,p)+bisect_right(neg,p))/2 for p in pos)
    return {"positive_scene_windows":len(pos),"negative_scene_windows":len(neg),
            "pairwise_win_percent":round(100*wins/(len(pos)*len(neg)),3) if pos and neg else None}


def fit_scene(config_path, flow, policy, holdout):
    manifest = read(config_path)
    held_path = holdout.resolve()
    sources = {r["id"]:(read(Path(r["features"])),read(Path(r["hud"]))) for r in manifest}
    if any(Path(features["video"]).resolve()==held_path for features,_ in sources.values()):
        raise ValueError("검증 원본을 추천 모델 학습에 포함할 수 없습니다.")
    projects = project_samples(config_path)
    output_paths = {row["id"]: row for row in manifest}
    for project in projects:
        project["feedback"] = notes_for_source(output_paths[project["id"]],project["video"])
        for game in project["games"]:
            game["scenes"] = candidates_for_match(game,sources[project["id"]][1])
    trials = list(product(MIXES, MARGINS, (False,True)))
    folds = []
    for held in projects:
        remaining = [p for p in projects if p is not held]
        weights = fit(scene_training(remaining), .06)
        stage = prepared_training_fold(held,remaining,sources,flow)
        ready = enhance_inputs(dict(stage),stage["edges"],sources[held["id"]][0],policy)
        candidates = [row for game in held["games"] for row in game["scenes"]]
        manual = merge_intervals(i for game in held["games"] for i in game["manual"])
        original = interval_seconds(intersection(ready["kept"],manual))
        metrics={"unchanged":{"delta":0.,"swaps":0}}
        for mix,margin,guard in trials:
            scored = raw_rank(ready["scored"],candidates,weights,mix)
            config = dict(mode="bridge",continuity_bonus=.06,margin=margin,fraction=MAX_TRANSFER)
            current = ready if guard else {**ready,"protected":stage["protected"]}
            next_cut,moves = within_games(current["kept"],current["zones"],current["edges"],
                                          current["hard"],current["protected"],scored,config)
            preserved = interval_seconds(intersection(next_cut,manual))
            metrics[f"{mix}:{margin}:{int(guard)}"] = dict(delta=round(preserved-original,6),swaps=len(moves))
        folds.append(dict(project=held["id"], results=metrics))
    totals = {name:sum(fold["results"][name]["delta"] for fold in folds) for name in folds[0]["results"]}
    choice = max(totals,key=totals.get)
    if choice == "unchanged":
        # Keep a candidate rank for review even when no edit policy wins calibration.
        mix,margin,guard = .35,.14,True
    else:
        mix,margin,guard = map(float,choice.split(":"))
    experiments=[name for name in totals if name!="unchanged"]
    best_experiment=max(experiments,key=totals.get)
    return dict(model="scene_context_ranker", weights=fit(scene_training(projects),.06),
                mix=mix, margin=margin, guard=bool(guard), ranking_config=choice,
                experiment=best_experiment, fraction=MAX_TRANSFER, validation=folds, validation_total=totals,
                training=[dict(project=p["id"],video=p["video"],matches=len(p["games"]),
                               candidate_count=sum(len(g["scenes"]) for g in p["games"]),
                               review_count=len(p["feedback"])) for p in projects],
                holdout=str(held_path))


def apply_scene(model, features, audio, marks, base, donor, policy, experimental=False):
    video=Path(features["video"]).resolve()
    if video != Path(model["holdout"]).resolve() or any(
        video == Path(row["video"]).resolve() for row in model["training"]
    ):
        raise ValueError("학습과 분리된 검증 원본을 사용하세요.")
    stage=prepare_budget(donor,features,audio,base)
    bare_protected=stage["protected"]
    enhance_inputs(stage,base["flow_bridges"],features,policy)
    previous=base["keep_for_first_pass"]
    scenes = [scene for start,end in stage["zones"]
              for scene in scene_vectors(make_features(features,audio,start,end), marks)]
    mix,margin,guard = model["mix"],model["margin"],model["guard"]
    if experimental:
        mix,margin,guard = map(float,model["experiment"].split(":"))
    scored=raw_rank(stage["scored"],scenes,model["weights"],mix)
    pinned = [move["scene"] for move in base.get("budget_exchanges", [])]
    protected=merge_intervals((stage["protected"] if guard else bare_protected)+pinned)
    config=dict(mode="bridge",continuity_bonus=.06,margin=margin,fraction=model["fraction"])
    if model["ranking_config"]!="unchanged" or experimental:
        kept, changes=within_games(previous,stage["zones"],base["flow_bridges"],stage["hard"],
                                    protected,scored,config)
    else:
        kept, changes=previous,[]
    signals=base["signals"]
    omitted=subtract_intervals(stage["zones"],kept)
    scoring=Scores(scored)
    recommendations=[]
    for row in base["high_priority_review"]:
        span=[[row["start_seconds"],row["end_seconds"]]]
        score=scoring.mean(span)
        recommendations.append({**row,"model_score":score or row.get("model_score"),
                                "signs":[*row["signs"],"scene_rank"] if score else row["signs"]})
    return {**base,"scope_kind":"full_source_scene_ranking",
            "keep_for_first_pass":kept,"style":{"scene_model":model["model"],"holdout":model["holdout"]},
            "signals":{**signals,"style_omitted":omitted},
            "exclusion_candidates":sorted(omitted+signals["loss"]+signals["cancelled"]+signals["outside_match"]),
            "high_priority_review":recommendations,"scene_rank_swaps":changes,
            "scene_ranked_count":len(scenes)}, scored, stage["scored"], scenes


def compare(base, plan):
    source=base["scope"]
    manual,_=capcut_intervals(Path(base["capcut_comparison"]["draft"]),base["video"],source)
    games=[[game["start_time"],game["end_time"]] for game in base["matches"]
           if intersection([[game["start_time"],game["end_time"]]],manual)]
    previous,current=base["keep_for_first_pass"],plan["keep_for_first_pass"]
    added,removed=subtract_intervals(current,previous),subtract_intervals(previous,current)
    return dict(previous_total_seconds=interval_seconds(previous),ranked_total_seconds=interval_seconds(current),
                old=overlap_metrics(games,previous,manual),new=overlap_metrics(games,current,manual),
                added_manual=intersection(games,intersection(added,manual)),
                removed_manual=intersection(games,intersection(removed,manual)),
                added_manual_seconds=interval_seconds(intersection(games,intersection(added,manual))),
                removed_manual_seconds=interval_seconds(intersection(games,intersection(removed,manual))),
                added_seconds=interval_seconds(added),removed_seconds=interval_seconds(removed),
                loss_seconds=interval_seconds(intersection(current,plan["signals"]["loss"])),
                wait_seconds=interval_seconds(intersection(current,plan["signals"]["outside_match"])))


def main():
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(dest="cmd",required=True)
    for command,args in (
        ("train",("manifest","flow","policy","holdout","output")),
        ("apply",("model","base","features","audio","hud","budget","policy","output")),
    ):
        sub=commands.add_parser(command)
        for name in args:
            sub.add_argument("--"+name,type=Path,required=True)
        if command=="apply":
            sub.add_argument("--experimental",action="store_true")
    args=parser.parse_args()
    if args.cmd=="train":
        write(args.output,fit_scene(args.manifest,read(args.flow),read(args.policy)["config"],args.holdout))
    else:
        base=read(args.base)
        plan,scores,old_scores,scenes=apply_scene(read(args.model),read(args.features),read(args.audio),
                                read(args.hud),base,read(args.budget),read(args.policy)["config"],
                                args.experimental)
        write(args.output/"rough-cut.json",plan)
        manual,_=capcut_intervals(Path(base["capcut_comparison"]["draft"]),base["video"],base["scope"])
        evaluated=[[m["start_time"],m["end_time"]] for m in base["matches"]
                   if intersection([[m["start_time"],m["end_time"]]],manual)]
        ranked_scope=[row for row in scenes if intersection([[row[0],row[1]]],evaluated)]
        report=compare(base,plan)
        report["scene_ranking"]={"previous":scene_value_report(old_scores,ranked_scope,manual),
                                  "new":scene_value_report(scores,ranked_scope,manual)}
        write(args.output/"comparison.json",report)
        write(args.output/"scene-scores.json",scores)


if __name__=="__main__":
    main()
