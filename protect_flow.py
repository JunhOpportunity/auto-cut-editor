"""Calibrate trim protection on edited training games and apply to a held-out project."""

import argparse
from itertools import product
from pathlib import Path

from capcut_parser import merge_intervals
from edit_benchmark import capcut_intervals, overlap_metrics
from flow_budget import (bounds, grouped_candidates, prepare,
                         prepared_training_fold, prioritize)
from highlight_candidates import intersection, interval_seconds
from objective_flow import activity
from style_model import read, write
from style_refine import project_samples

PADDINGS = (0, 3, 6)
ACTIVITY_WEIGHTS = (0., .25, .5)


def protect_candidates(edges, zones, padding):
    grouped = grouped_candidates(edges)
    return intersection(zones, merge_intervals(
        (row["start_seconds"] - padding, row["end_seconds"] + padding) for row in grouped))


def blend_activity(scores, features, zones, weight):
    from objective_flow import mean_activity
    motion = [point for left, right in zones for point in activity(features,left,right)]
    return [(a,b,(1-weight)*score + weight*mean_activity(motion,a,b)) for a,b,score in scores]


def enhance_inputs(ready, edges, features, config):
    if config["guard"]:
        guarding = protect_candidates(edges, ready["zones"], config["padding"])
        ready["protected"] = merge_intervals(ready["protected"] + guarding)
    if config["activity"]:
        ready["scored"] = blend_activity(ready["scored"],features,ready["zones"],config["activity"])
    return ready


def calibrate(manifest, flow, fraction):
    rows=read(manifest)
    projects=project_samples(manifest)
    source_data={row["id"]:(read(Path(row["features"])),read(Path(row["hud"]))) for row in rows}
    variants=[dict(guard=False,padding=0,activity=0.)]+[
        dict(guard=True,padding=p,activity=w) for p,w in product(PADDINGS,ACTIVITY_WEIGHTS)]
    folds=[]
    for held in projects:
        others=[project for project in projects if project is not held]
        inputs=prepared_training_fold(held,others,source_data,flow)
        features,_=source_data[held["id"]]
        kept=inputs["kept"]
        duration=interval_seconds(kept)
        manual=merge_intervals(span for game in held["games"] for span in game["manual"])
        scenarios=[]
        for row in grouped_candidates(inputs["edges"]):
            scene=bounds(row)
            cost=round(scene[1]-scene[0]-interval_seconds(intersection([scene],kept)),6)
            if 5<=cost<=duration*fraction:
                scenarios.append(scene)
        values=[]
        for config in variants:
            local=enhance_inputs(dict(inputs),inputs["edges"],features,config)
            manual_lost = successes = 0
            for scene in scenarios:
                try:
                    _,moves=prioritize(kept,local["zones"],scene,local["hard"],local["protected"],
                                       local["scored"],fraction)
                except ValueError:
                    continue
                if moves:
                    manual_lost+=interval_seconds(intersection(moves[0]["removed"],manual))
                    successes+=1
            values.append(dict(successes=successes,manual_lost_seconds=manual_lost))
        folds.append(dict(project=held["id"], scenarios=len(scenarios), variants=values))
    if not sum(fold["scenarios"] for fold in folds):
        raise ValueError("학습 영상에서 평가할 흐름이 없습니다.")
    # Penalize options that appear safer merely because they refuse exchanges.
    objective=[]
    for index,_ in enumerate(variants):
        scores=[]
        for fold in folds:
            if fold["scenarios"]:
                row=fold["variants"][index]
                scores.append((row["manual_lost_seconds"] +
                               20*(fold["scenarios"]-row["successes"]))/fold["scenarios"])
        objective.append(sum(scores)/len(scores))
    # The new mode preserves connected scenes by design. Choose its settings from training.
    best=min(range(1,len(variants)),key=lambda i:objective[i])
    return dict(config=variants[best], variants=variants, objective=objective, folds=folds,
                training=[dict(project=p["id"],video=p["video"]) for p in projects])


def protected_plan(baseline, features, audio, budget, policy, at):
    from cut_gaps import subtract_intervals
    ready=prepare(budget,features,audio,baseline)
    enhance_inputs(ready,baseline["flow_bridges"],features,policy["config"])
    kept=baseline["keep_for_first_pass"]
    target=next((bounds(row) for row in baseline["flow_candidates"]
                 if row["start_seconds"]<=at<row["end_seconds"]),None)
    if target is None:
        raise ValueError("해당 시각이 교전 후보에 속하지 않습니다.")
    new,exchanges=prioritize(kept,ready["zones"],target,ready["hard"],ready["protected"],
                             ready["scored"],ready["fraction"])
    signals=baseline["signals"]
    omitted=subtract_intervals(ready["zones"],new)
    return {**baseline, "scope_kind":"full_source_protected_flow", "budget_mode":"protected_manual_priority",
            "keep_for_first_pass":new, "signals":{**signals,"style_omitted":omitted},
            "exclusion_candidates":sorted(omitted+signals["loss"]+signals["cancelled"]+signals["outside_match"]),
            "budget_exchanges":exchanges, "budget_seconds":interval_seconds(kept),
            "donor_policy":policy["config"]},ready


def evaluate(baseline, previous, final):
    from cut_gaps import subtract_intervals
    source=baseline["scope"]
    manual,_=capcut_intervals(Path(baseline["capcut_comparison"]["draft"]),baseline["video"],source)
    games=[[m["start_time"],m["end_time"]] for m in baseline["matches"]
           if intersection([[m["start_time"],m["end_time"]]],manual)]
    versions={}
    reference=baseline["keep_for_first_pass"]
    for key,doc in (("base",baseline),("previous",previous),("protected",final)):
        keeps=doc["keep_for_first_pass"]
        trimmed=subtract_intervals(reference,keeps)
        added=subtract_intervals(keeps,reference)
        versions[key]=dict(total_seconds=interval_seconds(keeps),
                           manual_games=overlap_metrics(games,keeps,manual),
                           full_source=overlap_metrics(source,keeps,manual),
                           removed_manual=intersection(manual,trimmed),
                           removed_manual_seconds=interval_seconds(intersection(manual,trimmed)),
                           added_manual_seconds=interval_seconds(intersection(manual,added)),
                           loss_seconds=interval_seconds(intersection(keeps,baseline["signals"]["loss"])),
                           wait_seconds=interval_seconds(intersection(keeps,baseline["signals"]["outside_match"])))
    return versions


def main():
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(dest="command",required=True)
    for command,names in (("train",("manifest","flow","output")),
                          ("apply",("base","previous","features","audio","budget","policy","output"))):
        sub=commands.add_parser(command)
        for name in names:
            sub.add_argument("--"+name,type=Path,required=True)
        if command=="apply":
            sub.add_argument("--priority-at",type=float,required=True)
    args=parser.parse_args()
    if args.command=="train":
        write(args.output,calibrate(args.manifest,read(args.flow),.05))
    else:
        base=read(args.base)
        final,inputs=protected_plan(base,read(args.features),read(args.audio),read(args.budget),
                                     read(args.policy),args.priority_at)
        write(args.output/"rough-cut.json",final)
        write(args.output/"comparison.json",evaluate(base,read(args.previous),final))
        write(args.output/"protected-budget-input.json",inputs)


if __name__=="__main__":
    main()
