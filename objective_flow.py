"""Join split combat context within a match and a small edit-length budget."""

import argparse
from bisect import bisect_left, bisect_right
from itertools import product
import json
import math
from pathlib import Path
import re
import statistics

from capcut_parser import merge_intervals
from cut_gaps import subtract_intervals
from edit_benchmark import capcut_intervals, overlap_metrics
from highlight_candidates import intersection, interval_seconds
from match_first_pass import ELIGIBLE
from screen_detector import compact
from style_model import fit, read, write
from style_refine import (add_context, allocate, project_samples, score_windows, timecode,
                          training_weights)

BUDGET_FRACTION = .03
MAX_GAPS = (18, 28, 42, 60)
PROFILES = ("continuity", "objective", "balanced")
PERCENT = re.compile(r"(?<![\d.])(?:100|\d{1,2})(?:\.\d{1,2})?\s*%")
OBJECTIVE = re.compile(r"(?:거[점정][abc]?(?:공격|수비)|점령중|거점확보|화물.*(?:호위|목적지|경유지|막으)|추가시간)")
EDGE_SECONDS = 10


def marks_from_ocr(directory):
    result = []
    last_time, last_values = None, []
    for path in sorted(directory.glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        for time, _, _, _, lines in rows:
            hud = lines.get("queue", [])
            texts = [compact(s) for s in hud + lines.get("banner", [])]
            context = any(OBJECTIVE.search(text) for text in texts)
            values = sorted(float(x.strip(" %")) for s in hud for x in PERCENT.findall(s))
            progress = (last_time is not None and 0 < time-last_time <= 4 and values
                        and len(values) == len(last_values)
                        and any(.25 <= abs(a-b) <= 20 for a,b in zip(values,last_values)))
            if context or values:
                result.append((time, bool(context or len(values)>=2), bool(progress)))
            last_values, last_time = values,time
    if not result:
        raise ValueError(f"거점 HUD를 읽을 입력이 없습니다. {directory}")
    return result


def marked_fraction(marks, left, right):
    rows = [row for row in marks if left <= row[0] < right]
    expected = max(1, (right - left) / 2)
    objective = min(1, sum(row[1] for row in rows)/expected)
    progress = min(1, sum(row[2] for row in rows)/expected)
    return objective,progress


def rank(values):
    ordered=sorted(values)
    return [(bisect_left(ordered,v)+bisect_right(ordered,v))/(2*len(values)) for v in values]


def activity(features, start, end):
    columns = [features["names"].index(name)+2 for name in
               ("game_peak_motion","game_motion","red_fraction","audio_dynamic")]
    relevant = [row for row in features["windows"] if row[0] < end and row[1] > start]
    by_column = [rank([row[col] for row in relevant]) for col in columns]
    return [(max(start,row[0]),min(end,row[1]),.40*peak+.25*motion+.20*red+.15*audio)
            for row,(peak,motion,red,audio) in zip(relevant,zip(*by_column),strict=True)]


def mean_activity(profile, left, right):
    pairs=[(min(right,b)-max(left,a),value) for a,b,value in profile if a<right and b>left]
    duration=sum(t for t,_ in pairs)
    return sum(t*v for t,v in pairs)/duration if duration else 0.


def flow_edges(scope, previous, hard, profile, marks, max_gap):
    edges=[]
    safe = subtract_intervals(scope,hard)
    for left,right in zip(previous,previous[1:]):
        start,end=left[1],right[0]
        if not 1.0 <= end-start <= max_gap or intersection([[start,end]],safe) != [[start,end]]:
            continue
        begin=max(left[0],start-EDGE_SECONDS)
        finish=min(right[1],end+EDGE_SECONDS)
        if min(start-begin,finish-end)<2:
            continue
        before=mean_activity(profile,begin,start)
        interior=mean_activity(profile,start,end)
        after=mean_activity(profile,end,finish)
        hud,progress=marked_fraction(marks,start,end)
        if max(before,interior,after)<.45 or min(before,after)<.23:
            continue
        edges.append(dict(start=start,end=end,scene_start=begin,scene_end=finish,
                          activity_before=before,activity_inside=interior,activity_after=after,
                          objective_hud=hud,objective_progress=progress))
    return edges


def edge_value(edge, mode):
    flank=(edge["activity_before"]+edge["activity_after"])/2
    lull=max(0,flank-edge["activity_inside"])
    motion=.45*flank+.25*edge["activity_inside"]+.15*lull
    hud,progress=edge["objective_hud"],edge["objective_progress"]
    duration=edge["end"]-edge["start"]
    if mode=="continuity":
        return motion+.1*min(1,12/duration)
    if mode=="objective":
        return motion+.20*hud+.48*progress
    return motion+.22*progress+.12*hud+.07*min(1,18/duration)


def choose_bridges(edges, budget, profile):
    """Choose intact gaps while conservatively rounding their budget costs up."""
    size=math.floor(budget+1e-8)
    states={0:(0.,())}
    for i,edge in enumerate(edges):
        duration=edge["end"]-edge["start"]
        cost=math.ceil(duration-1e-8)
        value=duration*edge_value(edge,profile)
        for used,(previous,selected) in list(states.items()):
            future=used+cost
            if future<=size and previous+value>states.get(future,(-1.,()))[0]:
                states[future]=(previous+value,(*selected,i))
    _,picks=max(states.values(),key=lambda row:row[0])
    return [edges[i] for i in picks]


def select_flow(edges, budget, short_gap, short_profile, long_profile, long_count):
    """Reserve room for long continuations, then add high-value short bridges."""
    strong = [e for e in edges if e["end"]-e["start"] > short_gap
              and e["objective_progress"] > .10]
    remaining = budget
    selected = []
    used_matches = set()
    for edge in sorted(strong, key=lambda e:-edge_value(e,long_profile)):
        cost = edge["end"]-edge["start"]
        if edge["match"] not in used_matches and cost <= remaining:
            selected.append(edge)
            used_matches.add(edge["match"])
            remaining -= cost
        if len(selected)==long_count:
            break
    short=[e for e in edges if e["end"]-e["start"]<=short_gap]
    return selected+choose_bridges(short,remaining,short_profile)


def eligible_game(features, prior, hard, marks, start, end, max_gap):
    scope=[[start,end]]
    return flow_edges(scope,intersection(scope,prior),hard,activity(features,start,end),marks,max_gap)


def calibrate(path):
    manifest=read(path)
    projects=project_samples(path)
    inputs={r["id"]:(read(Path(r["features"])),read(Path(r["hud"]))) for r in manifest}
    training_takes=[b-a for project in projects for game in project["games"] for a,b in game["manual"]]
    review_limit=10*math.ceil(statistics.quantiles(training_takes,n=10)[-1]/10)
    folds=[]
    fold_data=[]
    for holdout in projects:
        other=[p for p in projects if p is not holdout]
        initial=fit(list(training_weights(other,"frame")), .035)
        contextual=fit(list(training_weights(other,"context")), .035)
        quota=statistics.fmean(interval_seconds(g["manual"])/(g["end"]-g["start"])
                               for p in other for g in p["games"])
        features, markings=inputs[holdout["id"]]
        games=[]
        total_kept=0
        for g in holdout["games"]:
            scope=[[g["start"],g["end"]]]
            old=allocate(score_windows(g["windows"],initial,"frame",1),scope,[],
                         quota*(g["end"]-g["start"]))
            reaction=add_context(score_windows(g["windows"],contextual,"context",1),scope,old,
                                 g["audio"],.03*interval_seconds(old),"reaction_only")
            prior=merge_intervals(old+reaction)
            total_kept+=interval_seconds(prior)
            games.append((g,prior))
        manual=merge_intervals(span for g,_ in games for span in g["manual"])
        results={}
        for gap,mode in product(MAX_GAPS,PROFILES):
            edges=[e for g,p in games for e in eligible_game(features,p,[],markings,g["start"],g["end"],gap)]
            chosen=choose_bridges(edges,total_kept*BUDGET_FRACTION,mode)
            added=merge_intervals((e["start"],e["end"]) for e in chosen)
            results[f"{gap}:{mode}"]={"added":interval_seconds(added),
                                      "recovered":interval_seconds(intersection(added,manual))}
        folds.append(dict(project=holdout["id"],results=results))
        flow=[{**edge,"match":index}
              for index,(game,prior) in enumerate(games)
              for edge in eligible_game(features,prior,[],markings,game["start"],game["end"],review_limit)]
        fold_data.append((flow,total_kept*BUDGET_FRACTION,manual))
    overall={k:sum(f["results"][k]["recovered"] for f in folds) for k in folds[0]["results"]}
    choice=max(overall,key=overall.get)
    gap,mode=choice.split(":")
    short_gap=int(gap)
    long_validation={}
    for profile,count in product(PROFILES,(1,2)):
        per_fold=[]
        for edges,budget,manual in fold_data:
            selected=select_flow(edges,budget,short_gap,mode,profile,count)
            added=merge_intervals((e["start"],e["end"]) for e in selected)
            recovered=interval_seconds(intersection(added,manual))
            long_seconds=interval_seconds(intersection(
                merge_intervals((e["start"],e["end"]) for e in selected if e["end"]-e["start"]>short_gap),manual))
            per_fold.append(dict(recovered=recovered,long_seconds=long_seconds))
        long_validation[f"{profile}:{count}"]=per_fold
    selected=max(long_validation,key=lambda key:sum(
        row["recovered"]+row["long_seconds"] for row in long_validation[key]))
    profile,count=selected.split(":")
    return dict(max_gap_seconds=short_gap,review_gap_seconds=review_limit,profile=mode,
                long_profile=profile,long_count=int(count),long_validation=long_validation,
                budget_fraction=BUDGET_FRACTION,
                training=[dict(project=p["id"],video=p["video"]) for p in projects],
                training_total_recovered_seconds=overall,folds=folds)


def flow_plan(model, features, markings, base):
    source=Path(features["video"]).resolve()
    if source in {Path(row["video"]).resolve() for row in model["training"]}:
        raise ValueError("학습 영상은 홀드아웃으로 적용할 수 없습니다.")
    if source != Path(base["video"]).resolve() or interval_seconds(merge_intervals(
        (a,b) for a,b,*_ in features["windows"]
    ))!=base["duration_seconds"]:
        raise ValueError("동일 영상의 전체 원본 특징이 필요합니다.")
    signals=base["signals"]
    old=base["keep_for_first_pass"]
    hard=merge_intervals(signals["loss"]+signals["cancelled"]+signals["outside_match"]+
                        intersection(signals["death_wait"],merge_intervals(base["exclusion_candidates"])))
    edges=[]
    playable=[]
    for game in base["matches"]:
        start,end=game["start_time"],game["end_time"]
        if game["result"] not in ELIGIBLE:
            continue
        playable.append([start,end])
        for edge in eligible_game(features,old,hard,markings,start,end,model["review_gap_seconds"]):
            edges.append({**edge,"match":game["match_id"],"score":edge_value(edge,model["profile"])})
    picks=select_flow(edges,interval_seconds(old)*model["budget_fraction"],model["max_gap_seconds"],
                      model["profile"],model["long_profile"],model["long_count"])
    added=merge_intervals((e["start"],e["end"]) for e in picks)
    kept=merge_intervals(old+added)
    flow_spans=merge_intervals((e["scene_start"],e["scene_end"]) for e in edges)
    rows=[]
    for start,end in flow_spans:
        component=[e for e in edges if e["scene_start"]<end and e["scene_end"]>start]
        included=intersection([[start,end]],added)
        rows.append(dict(start_seconds=start,end_seconds=end,
                         signs=["objective_flow"]+(["objective_progress"] if any(
                             e["objective_progress"]>.10 for e in component) else []),
                         model_score=min(1,max(e["score"] for e in component)),
                         priority="high",chat_events=[],added_seconds=interval_seconds(included)))
    priority=rows+[row for row in base["high_priority_review"]
                   if not intersection([[row["start_seconds"],row["end_seconds"]]],flow_spans)]
    omitted=subtract_intervals(playable,kept)
    return {**base,"scope_kind":"full_source_objective_flow",
            "keep_for_first_pass":kept,"signals":{**signals,"style_omitted":omitted},
            "exclusion_candidates":sorted(omitted+signals["loss"]+signals["cancelled"]+signals["outside_match"]),
            "high_priority_review":sorted(priority,key=lambda row:row["start_seconds"]),
            "flow_candidates":rows,"flow_bridges":edges,"flow_promoted":picks,"flow_added":added,
            "flow_policy":model["profile"]}


def compare(base, plan, audit):
    whole=base["scope"]
    manual,_=capcut_intervals(Path(base["capcut_comparison"]["draft"]),base["video"],whole)
    games=[[g["start_time"],g["end_time"]] for g in base["matches"]
           if intersection([[g["start_time"],g["end_time"]]],manual)]
    old,new=base["keep_for_first_pass"],plan["keep_for_first_pass"]
    added=subtract_intervals(new,old)
    all_flow=merge_intervals((r["start_seconds"],r["end_seconds"]) for r in plan["flow_candidates"])
    audited=[]
    for row in audit["missed_segments"]:
        span=[[row["start"],row["end"]]]
        remaining=subtract_intervals(span,old)
        audited.append(dict(match=row["match"],start=row["start"],end=row["end"],
                            start_time=timecode(row["start"]),end_time=timecode(row["end"]),
                            previously_unrestored_seconds=interval_seconds(remaining),
                            flow_candidate_seconds=interval_seconds(intersection(remaining,all_flow)),
                            newly_edited_seconds=interval_seconds(intersection(remaining,added)),
                            new_edit_intervals=intersection(remaining,added),
                            candidate_intervals=intersection(span,all_flow)))
    return dict(old=overlap_metrics(games,old,manual),new=overlap_metrics(games,new,manual),
                old_total_seconds=interval_seconds(old),new_total_seconds=interval_seconds(new),
                added_seconds=interval_seconds(added),added_manual_seconds=interval_seconds(
                    intersection(games,intersection(added,manual))),
                removed_old_seconds=interval_seconds(subtract_intervals(old,new)),
                candidate_count=len(plan["flow_candidates"]), promoted_gaps=len(plan["flow_promoted"]),
                newly_reviewable_seconds=interval_seconds(merge_intervals(
                    (a,b) for r in audited for a,b in intersection(r["candidate_intervals"],subtract_intervals(
                        [[r["start"],r["end"]]],old)))),
                loss_seconds_remaining=interval_seconds(intersection(new,plan["signals"]["loss"])),
                wait_seconds_remaining=interval_seconds(intersection(new,plan["signals"]["outside_match"])),
                original_missed=audited)


def main():
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(dest="command",required=True)
    for command,arguments in (("hud",("ocr","output")),("train",("manifest","output")),
                              ("apply",("model","features","hud","base","audit","output"))):
        sub=commands.add_parser(command)
        for name in arguments:
            sub.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    if args.command=="hud":
        write(args.output,marks_from_ocr(args.ocr))
    elif args.command=="train":
        write(args.output,calibrate(args.manifest))
    else:
        base=read(args.base)
        plan=flow_plan(read(args.model),read(args.features),read(args.hud),base)
        write(args.output/"rough-cut.json",plan)
        write(args.output/"comparison.json",compare(base,plan,read(args.audit)))


if __name__=="__main__":
    main()
