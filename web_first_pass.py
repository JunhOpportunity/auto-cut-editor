"""Analyze a locally uploaded MP4 using the saved editing models."""
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from capcut_parser import merge_intervals
from cut_gaps import subtract_intervals
from hard_negative_review import gameplay_marks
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
    with ScreenDetector() as detector, frames(video, FPS, start, end) as sampled:
        return [(time, *detector.detect(frame)) for time, frame in sampled]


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
    if not plan["keep_for_first_pass"]:
        raise ValueError("현재 편집 기준으로 남길 경기 장면이 없습니다.")
    plan["exclusion_candidates"] = subtract_intervals(plan["scope"], merge_intervals(plan["keep_for_first_pass"]))
    prior_export = ROOT / "output/full-first-pass/1228-auto-edit/export.json"
    if prior_export.is_file():
        project = Path(read(prior_export)["folder"])
        if (project / "draft_info.json").is_file():
            plan["export_template"] = str(project / "draft_info.json")
    write(result / "rough-cut.json", plan)
    write(result / "matches.json", analysis)
