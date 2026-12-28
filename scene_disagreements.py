"""Build out-of-fold edit disagreement queues on historically reviewed games."""

import argparse
import csv
from pathlib import Path
import statistics

from capcut_parser import merge_intervals
from cut_gaps import subtract_intervals
from flow_budget import Scores
from highlight_candidates import intersection, interval_seconds
from objective_flow import marked_fraction
from scene_rank import candidates_for_match, raw_rank, scene_training
from style_model import fit, read, write
from style_refine import allocate, laughter_windows, project_samples, score_windows, timecode, training_weights

MIN_DELTA = .5
MAX_BOUNDARY_SHIFT = 8.
CHUNK_SECONDS = 40.
AMBIGUITY = .07
KINDS = ("manual_only", "model_only", "uncertain", "boundary_difference", "policy_loss")


def boundary_pairs(manual, predicted):
    """Pair scenes only when they overlap substantially and differ at the edges."""
    matches = []
    for m_index, human in enumerate(manual):
        for a_index, auto in enumerate(predicted):
            if max(abs(human[0]-auto[0]),abs(human[1]-auto[1])) > MAX_BOUNDARY_SHIFT:
                continue
            common = interval_seconds(intersection([human],[auto]))
            union = max(human[1],auto[1])-min(human[0],auto[0])
            if common / union < .55 or union-common < MIN_DELTA:
                continue
            matches.append((common/union,m_index,a_index))
    human_used, model_used, paired = set(),set(),[]
    for _,m_index,a_index in sorted(matches,reverse=True):
        if m_index in human_used or a_index in model_used:
            continue
        human,auto=manual[m_index],predicted[a_index]
        # Do not put neighbouring independent scenes inside a boundary edit.
        scene=[min(human[0],auto[0]),max(human[1],auto[1])]
        others=[span for i,span in enumerate(manual) if i!=m_index]
        others += [span for i,span in enumerate(predicted) if i!=a_index]
        if intersection([scene],merge_intervals(others)):
            continue
        human_used.add(m_index)
        model_used.add(a_index)
        paired.append(scene)
    return sorted(paired)


def split_long(spans):
    for start,end in spans:
        count=max(1,int((end-start+CHUNK_SECONDS-1e-6)//CHUNK_SECONDS))
        width=(end-start)/count
        for i in range(count):
            yield round(start+i*width,6),round(start+(i+1)*width,6)


def candidate_parts(manual, predicted, policy_loss=False):
    if policy_loss:
        return [("policy_loss",a,b) for a,b in split_long(manual) if b-a>=MIN_DELTA]
    boundaries=boundary_pairs(manual,predicted)
    results=[("boundary_difference",a,b) for a,b in boundaries]
    for kind,left,right in (("manual_only",manual,predicted),("model_only",predicted,manual)):
        those=subtract_intervals(subtract_intervals(left,right),boundaries)
        results.extend((kind,a,b) for a,b in split_long(those) if b-a>=MIN_DELTA)
    return results


def priority_info(direction, start, end, cutoff, ranking, marks, laughter):
    score=ranking.mean([[start,end]])
    distance=abs(score-cutoff)
    hud, progression=marked_fraction(marks,start,end)
    reaction=bool(intersection([[start,end]],laughter))
    kind=direction
    if direction in ("manual_only","model_only") and distance<=AMBIGUITY:
        kind="uncertain"
    weights={"manual_only":.52,"model_only":.45,"uncertain":.60,"boundary_difference":.48,"policy_loss":.06}
    value=(weights[kind]+.12*(1-min(distance/.18,1))+.08*min((end-start)/15,1)
           +.08*progression+.06*reaction)
    return kind,round(value,6),round(score,6)


def build_queue(project, other, features, marks, mix):
    frame=fit(list(training_weights([other],"frame")),.035)
    weights=fit(scene_training([other]),.06)
    quota=statistics.fmean(interval_seconds(game["manual"])/(game["end"]-game["start"])
                           for game in other["games"])
    rows,model_kept,scope,summary=[],[],[],[]
    for game in project["games"]:
        start,end=game["start"],game["end"]
        window=[[start,end]]
        scope.extend(window)
        ranked=raw_rank(score_windows(game["windows"],frame,"frame",1),game["scenes"],weights,mix)
        kept_budget=(end-start)*quota
        predicted=allocate(ranked,window,[],kept_budget) if game["result"]!="loss" else []
        model_kept.extend(predicted)
        manual=game["manual"]
        summary.append(dict(match_start=start,match_end=end,result=game["result"],
                            manual_seconds=interval_seconds(manual),model_seconds=interval_seconds(predicted),
                            manual_not_model_seconds=interval_seconds(subtract_intervals(manual,predicted)),
                            model_not_manual_seconds=interval_seconds(subtract_intervals(predicted,manual))))
        cutoff=min((score for a,b,score in ranked if intersection([[a,b]],predicted)),default=0.5)
        ranking=Scores(ranked)
        laughter=laughter_windows(game["audio"])
        for direction,left,right in candidate_parts(manual,predicted,game["result"]=="loss"):
            kind,priority,score=priority_info(direction,left,right,cutoff,ranking,marks,laughter)
            span=[[left,right]]
            rows.append(dict(start_seconds=left,end_seconds=right,kind=kind,direction=direction,
                             feedback_priority=priority,model_score=score,
                             score_cutoff=round(cutoff,6),match_start=start,
                             capcut_seconds=interval_seconds(intersection(span,manual)),
                             model_seconds=interval_seconds(intersection(span,predicted))))
    rows.sort(key=lambda row:(-row["feedback_priority"],row["start_seconds"]))
    for i,row in enumerate(rows,1):
        row["review_order"]=i
    scope=merge_intervals(scope)
    policy=sum(r["manual_not_model_seconds"] for r in summary if r["result"]=="loss")
    missed=sum(r["manual_not_model_seconds"] for r in summary if r["result"]!="loss")
    plan=dict(video=features["video"],duration_seconds=features["duration_seconds"],
              scope_kind="scene_disagreement_review",scope=scope,review_only=True,
              label_role="training_feedback",review_candidates=rows,model_kept=merge_intervals(model_kept),
              exclusion_candidates=[],capcut_comparison={"draft":project["draft"]})
    diagnostics=dict(training_project=other["id"],evaluation_project=project["id"],
                     manual_only_seconds=round(missed,6),policy_loss_used_seconds=round(policy,6),
                     model_only_seconds=round(sum(r["model_not_manual_seconds"] for r in summary),6),
                     candidate_count={kind:sum(row["kind"]==kind for row in rows) for kind in KINDS},
                     matches=summary)
    return plan,diagnostics


def run(manifest, output, mix):
    rows=read(manifest)
    projects=project_samples(manifest)
    if len(projects)!=2:
        raise ValueError("두 편을 서로 번갈아 검증할 매니페스트가 필요합니다.")
    inputs={r["id"]:(r,read(Path(r["features"])),read(Path(r["hud"]))) for r in rows}
    for p in projects:
        row,_,marks=inputs[p["id"]]
        game_records={g["start"]:g for g in row["matches"]}
        p.update(draft=row["draft"],feedback=[])
        for game in p["games"]:
            game["scenes"]=candidates_for_match(game,marks)
            game["result"]=game_records[game["start"]]["result"]
    for p in projects:
        other=next(other for other in projects if other is not p)
        _,features,marks=inputs[p["id"]]
        plan,detail=build_queue(p,other,features,marks,mix)
        dest=output/(p["id"]+"-feedback")
        write(dest/"rough-cut.json",plan)
        write(dest/"comparison.json",detail)
        with (dest/"review-order.csv").open("w",newline="",encoding="utf-8-sig") as stream:
            columns=["review_order","kind","direction","start_time","end_time","capcut_seconds",
                     "model_seconds","model_score","score_cutoff"]
            writer=csv.DictWriter(stream,fieldnames=columns,extrasaction="ignore")
            writer.writeheader()
            for row in plan["review_candidates"]:
                writer.writerow(dict(**row,start_time=timecode(row["start_seconds"]),
                                     end_time=timecode(row["end_seconds"])))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mix",type=float,default=.35)
    args=parser.parse_args()
    run(args.manifest,args.output,args.mix)


if __name__=="__main__":
    main()
