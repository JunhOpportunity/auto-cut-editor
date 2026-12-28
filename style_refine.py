"""Train contextual cut ranking and evaluate a fixed-budget held-out edit."""

import argparse
import csv
from pathlib import Path
import statistics

from capcut_parser import merge_intervals
from cut_gaps import subtract_intervals
from edit_benchmark import capcut_intervals, overlap_metrics
from highlight_candidates import intersection, interval_seconds
from match_first_pass import ELIGIBLE
from style_model import examples, fit, probability, read, write

MODES = ("frame", "context", "context_audio")
RADII = (1, 3, 6)
PENALTY = .035
EXTENSION_FRACTION = .03
EXTENSION_MODES = ("rank", "boundary", "bridge", "reaction", "boundary_reaction", "boundary_guard", "reaction_only")


def join_source(features, audio):
    if Path(features["video"]).resolve() != Path(audio["video"]).resolve() or (
        abs(features["duration_seconds"] - audio["duration_seconds"]) > .1
    ):
        raise ValueError("음향 특징과 영상 특징의 원본이 다릅니다.")


def neighborhoods(values, radius):
    totals = [0.]
    for value in values:
        totals.append(totals[-1] + value)
    for index in range(len(values)):
        left, right = max(0, index-radius), min(len(values), index+radius+1)
        yield (totals[right] - totals[left]) / (right-left)


def make_features(data, audio, left, right):
    base = list(examples(data, left, right))
    cue_spans = {
        kind: merge_intervals((r["start_seconds"] - 2, r["end_seconds"] + 3)
                              for r in audio["review_cues"] if r["evidence"] == kind)
        for kind in ("laughter", "vocal_burst")
    }
    cue_spans["silence"] = merge_intervals(audio["silence_cut_intervals"])
    columns = list(zip(*(row[2][1:1+len(data["names"])] for row in base)))
    context = list(zip(*(list(neighborhoods(col, n)) for n in (2, 5) for col in columns), strict=True))
    cue_vector = []
    for start, end, _ in base:
        cue_vector.append([interval_seconds(intersection([[start, end]], ranges)) / (end-start)
                           for ranges in cue_spans.values()])
    cue_context = list(zip(*(list(neighborhoods(col, 2)) for col in zip(*cue_vector)), strict=True))
    return [(a, b, dict(frame=x, context=[*x, *local],
                        context_audio=[*x, *local, *cue, *cue_near]))
            for (a,b,x),local,cue,cue_near in zip(base,context,cue_vector,cue_context,strict=True)]


def project_samples(manifest):
    projects = []
    for row in read(manifest):
        data, audio = read(Path(row["features"])), read(Path(row["audio"]))
        join_source(data, audio)
        manual, _ = capcut_intervals(Path(row["draft"]), data["video"], [[0, data["duration_seconds"]]])
        games = []
        for game in row["matches"]:
            selected = intersection([[game["start"], game["end"]]], manual)
            if selected:
                windows = make_features(data, audio, game["start"], game["end"])
                samples = [(vectors, min(1, interval_seconds(intersection([[a,b]],selected))/(b-a)), b-a)
                           for a,b,vectors in windows]
                games.append(dict(windows=windows, weights=samples, manual=selected,
                                  start=game["start"], end=game["end"], audio=audio))
        if not games:
            raise ValueError("학습할 수동 편집 경기가 없습니다.")
        projects.append(dict(id=row["id"], video=data["video"], games=games))
    if len({p["video"] for p in projects}) != len(projects) or len(projects) < 2:
        raise ValueError("서로 다른 학습 영상 두 편 이상이 필요합니다.")
    return projects


def training_weights(projects, mode):
    for project in projects:
        rows = [row for game in project["games"] for row in game["weights"]]
        total = sum(w for _,_,w in rows)
        yield from ((vectors[mode], y, w/total) for vectors,y,w in rows)


def score_windows(windows, weights, mode, radius):
    p = [probability(weights, vectors[mode]) for _,_,vectors in windows]
    if radius == 1:
        smooth = [(p[max(0,i-1)] + 2*v + p[min(i+1,len(p)-1)]) / 4 for i,v in enumerate(p)]
    else:
        smooth = [(v+context) / 2 for v,context in zip(p,neighborhoods(p,radius),strict=True)]
    return [(a,b,v) for (a,b,_),v in zip(windows,smooth,strict=True)]


def allocate(ranked, eligible, anchors, budget):
    """Spend the remaining time budget on ranked portions of eligible windows."""
    kept = intersection(eligible, anchors)
    remaining = subtract_intervals(eligible, kept)
    seconds = budget - interval_seconds(kept)
    for start, end, _ in sorted(ranked, key=lambda row: (-row[2], row[0])):
        if seconds <= 1e-7:
            break
        for a,b in intersection([[start,end]], remaining):
            right = min(b, round(a+seconds,6))
            if right > a:
                kept.append([a,right])
                seconds -= right-a
            if seconds <= 1e-7:
                break
    return merge_intervals(kept)


def laughter_windows(audio):
    return merge_intervals((row["start_seconds"]-2, row["end_seconds"]+3)
                           for row in audio["review_cues"] if row["evidence"] == "laughter")


def add_context(ranked, eligible, previous, audio, budget, mode):
    available = subtract_intervals(eligible, previous)
    cues = laughter_windows(audio)
    if mode == "reaction_only":
        return allocate(ranked,intersection(available,cues),[],budget)
    ranked_additions=[]
    for a,b in available:
        # Keep one-second pieces adjacent to existing clips first when a gap is a short bridge.
        left_edge = any(abs(end-a)<1e-6 for _,end in previous)
        right_edge = any(abs(start-b)<1e-6 for start,_ in previous)
        cursor=a
        while cursor < b - 1e-7:
            stop=min(b,round(cursor+1,6))
            center=(cursor+stop)/2
            p=next((score for left,right,score in ranked if left<=center<right),0)
            distance=min(center-a if left_edge else 1e9, b-center if right_edge else 1e9)
            if mode in ("boundary", "boundary_reaction", "boundary_guard", "reaction_only"):
                p += .32 / (1+distance/3)
            elif mode == "bridge":
                p += .40 / (1+distance/3)
                if left_edge and right_edge and b-a<=10:
                    p += .20
            if mode in ("reaction", "boundary_reaction") and intersection([[cursor,stop]],cues):
                p += .45
            ranked_additions.append((cursor,stop,p))
            cursor=stop
    if mode == "boundary_guard":
        # Protect high-evidence reactions within one third of the small extension budget.
        reserved=allocate(ranked_additions,intersection(available,cues),[],budget/3)
        other=allocate(ranked_additions,subtract_intervals(available,reserved),[],
                       budget-interval_seconds(reserved))
        return merge_intervals(reserved+other)
    return allocate(ranked_additions,available,[],budget)


def validate_extensions(held, base_weights, context_weights, fraction):
    totals={method:dict(manual=0.,manual_reaction=0.,added=0.) for method in EXTENSION_MODES}
    for game in held["games"]:
        windows=game["windows"]
        scope=[[game["start"],game["end"]]]
        score=score_windows(windows,base_weights,"frame",1)
        prior=allocate(score,scope,[],fraction*(game["end"]-game["start"]))
        ranked=score_windows(windows,context_weights,"context",1)
        budget=interval_seconds(prior)*EXTENSION_FRACTION
        for mode in EXTENSION_MODES:
            addition=add_context(ranked,scope,prior,game["audio"],budget,mode)
            recovered=intersection(addition,game["manual"])
            totals[mode]["added"]+=interval_seconds(addition)
            totals[mode]["manual"]+=interval_seconds(recovered)
            totals[mode]["manual_reaction"]+=interval_seconds(intersection(recovered,laughter_windows(game["audio"])))
    return totals


def fit_refinement(manifest):
    projects = project_samples(manifest)
    folds = []
    for held in projects:
        rest = [p for p in projects if p is not held]
        models = {mode:fit(list(training_weights(rest,mode)),PENALTY) for mode in MODES}
        fraction = statistics.fmean(
            interval_seconds(g["manual"])/(g["end"]-g["start"]) for p in rest for g in p["games"])
        evaluation = {}
        for mode, weights in models.items():
            for radius in RADII:
                hit = manual_total = 0
                for game in held["games"]:
                    ranked = score_windows(game["windows"],weights,mode,radius)
                    scope = [[game["start"],game["end"]]]
                    kept = allocate(ranked,scope,[],fraction*(game["end"]-game["start"]))
                    hit += interval_seconds(intersection(kept,game["manual"]))
                    manual_total += interval_seconds(game["manual"])
                evaluation[f"{mode}:{radius}"] = hit/manual_total
        extensions=validate_extensions(held,models["frame"],models["context"],fraction)
        folds.append(dict(project=held["id"],recall_at_equal_duration=evaluation,
                          extension_validation=extensions))
    means = {key:statistics.fmean(r["recall_at_equal_duration"][key] for r in folds)
             for key in folds[0]["recall_at_equal_duration"]}
    best = max(means,key=means.get)
    mode, radius = best.split(":")
    extensions={
        method:{key:sum(r["extension_validation"][method][key] for r in folds)
                for key in ("manual","manual_reaction","added")}
        for method in EXTENSION_MODES}
    # Balance recovery and extra length on the training folds. Confirmed reactions
    # that editors retained count more, with a small denominator prior for tiny clips.
    extension_mode=max(extensions,key=lambda kind:(
        extensions[kind]["manual"]+2*extensions[kind]["manual_reaction"])/
        (10+extensions[kind]["added"]))
    extension_weights=fit(list(training_weights(projects,"context")),PENALTY)
    return dict(extension_mode=extension_mode, extension_budget_fraction=EXTENSION_FRACTION,
                extension_weights=extension_weights, extension_cv_seconds=extensions,
                mode=mode, radius=int(radius), weights=fit(list(training_weights(projects, mode)),PENALTY),
                training=[dict(project=p["id"],video=p["video"],matches=len(p["games"])) for p in projects],
                validation=folds, validation_mean=means)


def refined_plan(model, features, audio, baseline, previous, *, extend=False):
    join_source(features,audio)
    source = Path(features["video"]).resolve()
    if source in {Path(row["video"]).resolve() for row in model["training"]}:
        raise ValueError("학습 영상은 별도 검증 영상이 아닙니다.")
    if Path(previous["video"]).resolve() != source or Path(baseline["video"]).resolve() != source:
        raise ValueError("기존 컷과 특징의 원본이 다릅니다.")
    if interval_seconds(merge_intervals((a,b) for a,b,*_ in features["windows"])) != features["duration_seconds"]:
        raise ValueError("원본 전체 특징이 필요합니다.")
    signals = baseline["signals"]
    old = previous["keep_for_first_pass"]
    hard = merge_intervals(signals["loss"] + signals["cancelled"] + signals["outside_match"] + intersection(
        signals["death_wait"], merge_intervals(baseline["exclusion_candidates"])))
    anchors = merge_intervals(span for key in ("match_result","overtime","team_wipe")
                              for span in signals["review"].get(key, []))
    active, kept, recommendations = [], [], []
    for game in baseline["matches"]:
        if game["result"] not in ELIGIBLE:
            continue
        start,end=game["start_time"],game["end_time"]
        active.append([start,end])
        windows=make_features(features,audio,start,end)
        ranked=(score_windows(windows,model["extension_weights"],"context",1) if extend else
                score_windows(windows,model["weights"],model["mode"],model["radius"]))
        window = [[start,end]]
        legal = subtract_intervals(window,hard)
        duration = interval_seconds(intersection(window,old))
        extra=[]
        if extend:
            prior=intersection(window,old)
            extra=add_context(ranked,legal,prior,audio,
                              model["extension_budget_fraction"]*duration,model["extension_mode"])
            parts=merge_intervals(prior+extra)
        else:
            parts = allocate(ranked,legal,anchors,duration)
            if abs(interval_seconds(parts)-duration) > 0.001:
                raise ValueError("기존 경기 내보내기 길이와 맞추지 못했습니다.")
        kept.extend(parts)
        for a,b in parts:
            score=max((p for left,right,p in ranked if left<b and right>a),default=0)
            signs=["style_selected"]
            if intersecting := intersection([[a,b]],extra):
                if intersection(intersecting,laughter_windows(audio)):
                    signs.append("laughter")
            recommendations.append(dict(start_seconds=a,end_seconds=b,model_score=score,
                                        signs=signs,priority="high",chat_events=[]))
    extras = subtract_intervals(old, active)
    kept = merge_intervals(kept+extras)
    for a,b in extras:
        signs=["match_result"] if intersection([[a,b]],anchors) else ["off_game_reaction"]
        recommendations.append(dict(start_seconds=a,end_seconds=b,model_score=None,
                                    signs=signs,priority="high",chat_events=[]))
    omitted = subtract_intervals(active,kept)
    return {**previous, "scope_kind":"full_source_style_refined", "keep_for_first_pass":kept,
            "exclusion_candidates":sorted(omitted+signals["loss"]+signals["cancelled"]+signals["outside_match"]),
            "signals":{**signals,"style_omitted":omitted},
            "high_priority_review":sorted(recommendations,key=lambda row:row["start_seconds"]),
            "style":{**previous["style"],"ranking":model["mode"],"radius":model["radius"],
                     "planned_clips": len(kept), "length_budget": (
                         "add_up_to_3_percent_per_match" if extend else "previous_style_per_match"),
                     "extension_mode": model["extension_mode"] if extend else None}}


def timecode(sec):
    h,rest=divmod(sec,3600)
    m,s=divmod(rest,60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def audit(previous, actual, baseline, scores, updated=None):
    whole=previous["scope"]
    manual,_=capcut_intervals(Path(previous["capcut_comparison"]["draft"]),previous["video"],whole)
    kept=updated["keep_for_first_pass"] if updated else actual
    selected_games=[]
    rows=[]
    rescues=[]
    for game in baseline["matches"]:
        game_scope=[[game["start_time"],game["end_time"]]]
        selected=intersection(game_scope,manual)
        if not selected:
            continue
        selected_games += game_scope
        match_id=game["match_id"]
        ranks=[r for r in scores if r["match_id"]==match_id]
        budget=(game["end_time"]-game["start_time"])*previous["style"]["per_match_fraction"]
        cutoff=None
        for row in sorted(ranks,key=lambda r:-r["score"]):
            if budget <= 0:
                break
            cutoff=row["score"]
            budget-=row["end_seconds"]-row["start_seconds"]
        for a,b in subtract_intervals(selected,actual):
            span=[[a,b]]
            p=[r["score"] for r in ranks if r["start_seconds"]<b and r["end_seconds"]>a]
            restored=intersection(span,kept)
            rows.append(dict(match=match_id,start=a,end=b,start_time=timecode(a),end_time=timecode(b),
                             seconds=round(b-a,6),old_score_min=min(p,default=None),old_score_max=max(p,default=None),old_score_cutoff_approx=cutoff,
                             prior_rough_cut_seconds=interval_seconds(intersection(span,baseline["keep_for_first_pass"])),
                             old_death_wait_seconds=interval_seconds(intersection(span,baseline["signals"]["death_wait"])),
                             restored_seconds=interval_seconds(restored),restored=restored))
            rescues.extend(restored)
    before=overlap_metrics(selected_games,actual,manual)
    after=overlap_metrics(selected_games,kept,manual)
    return dict(missed_segments=rows,old=before,new=after,kept_old_seconds=interval_seconds(actual),
                kept_new_seconds=interval_seconds(kept),restored_seconds=interval_seconds(rescues),
                newly_missed_seconds=interval_seconds(subtract_intervals(intersection(selected_games,intersection(actual,manual)),kept)),
                old_missed_seconds=interval_seconds([[r["start"],r["end"]] for r in rows]),
                loss_seconds_remaining=interval_seconds(intersection(kept,baseline["signals"]["loss"])),
                wait_seconds_remaining=interval_seconds(intersection(kept,baseline["signals"]["outside_match"])))


def main():
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(dest="command",required=True)
    train=commands.add_parser("train")
    for name in ("manifest","output"):
        train.add_argument("--"+name,type=Path,required=True)
    evaluate=commands.add_parser("evaluate")
    for name in ("baseline","previous","exported","scores","output"):
        evaluate.add_argument("--"+name,type=Path,required=True)
    for name in ("model","features","audio"):
        evaluate.add_argument("--"+name,type=Path)
    evaluate.add_argument("--extend",action="store_true")
    args=parser.parse_args()
    if args.command=="train":
        write(args.output,fit_refinement(args.manifest))
        return
    if args.extend and not args.model:
        parser.error("--extend에는 학습 모델이 필요합니다.")
    previous,baseline=read(args.previous),read(args.baseline)
    actual,_=capcut_intervals(args.exported,previous["video"],previous["scope"])
    # Use the exported draft, including any frame rounding, as the comparison budget.
    if args.model:
        if not args.features or not args.audio:
            parser.error("모델 평가에는 원본 특징과 음향 파일이 필요합니다.")
        target=refined_plan(read(args.model),read(args.features),read(args.audio),baseline,
                            {**previous,"keep_for_first_pass":actual},extend=args.extend)
        write(args.output/"rough-cut.json",target)
    else:
        target=None
    result=audit(previous,actual,baseline,read(args.scores),target)
    write(args.output/"comparison.json",result)
    with (args.output/"missed.csv").open("w",newline="",encoding="utf-8-sig") as f:
        if result["missed_segments"]:
            fields=[k for k in result["missed_segments"][0] if k!="restored"]
            writer=csv.DictWriter(f,fields,extrasaction="ignore")
            writer.writeheader()
            writer.writerows(result["missed_segments"])


if __name__ == "__main__":
    main()
