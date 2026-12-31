"""Analyze a locally uploaded MP4 using the saved editing models."""
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from capcut_parser import merge_intervals
from chat_reactions import CHAT_ROI
from clip_evidence import collect_upload_evidence
from config import ROI
from cut_gaps import subtract_intervals
from hard_negative_review import gameplay_marks
from loss_review import add_loss_review
from match_first_pass import plan_for_matches
from match_tracker import MatchTracker
from objective_flow import flow_plan
from respawn_hud import hud_intervals, read_hud
from rough_audio import scan_scope_audio
from screen_detector import ScreenDetector
from style_features import extract
from style_model import apply_model, read, write
from style_refine import refined_plan
from video_reader import frames, video_duration

ROOT = Path(__file__).resolve().parent
FPS = .75


def scan(video, start, end):
    detector = ScreenDetector()
    detector.regions.update(clip_chat=CHAT_ROI, clip_notice=(.36,.51,.65,.76), clip_death=ROI["kill_feed"])
    with detector, frames(video, FPS, start, end) as sampled:
        return [(time, *detector.detect(frame)) for time, frame in sampled]


def reaction_quotes(video, audio, plan, status):
    from highlight_candidates import intersection
    from web_captions import transcribe

    cues = sorted(audio["review_cues"], key=lambda row:(row["evidence"] != "laughter", row["start_seconds"]))
    chosen = []
    for row in cues:
        a = max(0, row["start_seconds"]-4)
        b = min(plan["duration_seconds"], row["end_seconds"]+2)
        if intersection([[a,b]],plan["keep_for_first_pass"]) and not intersection([[a,b]],chosen):
            chosen = merge_intervals(chosen + [[a,b]])
            if len(chosen) >= 12:
                break
    if not chosen:
        return []
    try:
        return transcribe([(video,a,b,a) for a,b in chosen],lambda message: status("리액션 근거 · "+message))
    except (ValueError,OSError,subprocess.CalledProcessError):
        status("음성 전사를 사용할 수 없어 확인된 화면·음향 근거만 저장")
        return []


def make_plan(video, result, status):
    duration = video_duration(video)
    status("경기 화면과 음향을 분석하는 중")
    with ThreadPoolExecutor(max_workers=7) as pool:
        picture = pool.submit(extract, video)
        acoustic = pool.submit(scan_scope_audio, video, [[0, duration]])
        batches = [pool.submit(scan, video, start, min(start+360, duration))
                   for start in range(0, math.ceil(duration), 360)]
        tracker = MatchTracker()
        records = []
        for index, batch in enumerate(batches):
            for time, event, lines in batch.result():
                tracker.observe(time, event)
                records.append((time, lines))
            status(f"경기 화면 분석 {index + 1}/{len(batches)}")
        features = picture.result()
        features["names"] = list(features["names"])
        audio = {"video": str(video), "duration_seconds": duration, **acoustic.result()}
    matches = [match for match in tracker.finish(duration) if match["start_time"] is not None
               and match["end_time"] - match["start_time"] >= 15]
    if not matches:
        raise ValueError("경기 구간을 확인하지 못했습니다.")
    analysis = dict(video=str(video), duration_seconds=duration, analysis_start=0,
                    analysis_end=duration, matches=matches)
    hud = {"matches": []}
    for match in matches:
        signs = ((time, read_hud({key: lines.get(region, []) for key, region in
                  (("top", "queue"), ("left", "warmup"), ("bottom", "subtitle"))}))
                 for time, lines in records if match["start_time"] <= time < match["end_time"])
        intervals = hud_intervals(signs, match["end_time"], fps=FPS)
        hud["matches"].append(dict(respawn_intervals=intervals["respawn"], overtime=intervals["overtime"]))
    baseline = plan_for_matches(analysis, audio, hud)
    baseline["signals"]["review"]["overtime"] = [
        [row["start_seconds"], row["end_seconds"]] for game in hud["matches"] for row in game["overtime"]]
    status("추천 장면과 1차 컷을 만드는 중")
    style = ROOT / "output/style-validation"
    frame, _ = apply_model(read(style/"style-model.json"), features, baseline)
    refined = refined_plan(read(style/"refinement/model.json"), features, audio, baseline, frame, extend=True)
    marks = gameplay_marks((time, [row["text"] for row in lines.get("queue", [])])
                           for index,(time, lines) in enumerate(records) if index % 2 == 0)
    plan = flow_plan(read(style/"objective-flow-calibration/model.json"), features, marks, refined)
    status("채팅·교전 알림과 리액션 근거를 정리하는 중")
    speech = reaction_quotes(video, audio, plan, status)
    plan["recommendation_evidence"] = collect_upload_evidence(records, analysis, speech)
    plan["exclusion_candidates"] = subtract_intervals(plan["scope"], merge_intervals(plan["keep_for_first_pass"]))
    scene_model = style / "0718-learning/scene-model.json"
    if scene_model.is_file():
        model = read(scene_model)
        if video.resolve() not in {Path(row["video"]).resolve() for row in model["training"]}:
            plan = add_loss_review(plan, features, audio, hud, marks,
                                   read(style / "objective-flow-calibration/budget-model.json"), model)
    if not plan["keep_for_first_pass"] and not plan.get("loss_review_candidates"):
        raise ValueError("현재 편집 기준으로 남길 경기 장면이나 패배 경기 검토 후보가 없습니다.")
    prior_export = ROOT / "output/full-first-pass/1228-auto-edit/export.json"
    if prior_export.is_file():
        project = Path(read(prior_export)["folder"])
        if (project / "draft_info.json").is_file():
            plan["export_template"] = str(project / "draft_info.json")
    write(result / "rough-cut.json", plan)
    write(result / "matches.json", analysis)
