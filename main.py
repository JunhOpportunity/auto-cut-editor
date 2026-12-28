"""Command-line entry points for Overwatch analysis and CapCut extraction."""

import argparse
import json
import math
import shutil
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from audio_features import DEFAULT_MODEL, analyze_audio
from chat_reactions import CHAT_FPS, CHAT_ROI, CHAT_RULE_VERSION, prioritize_review, scan_chat, validate_chat_roi
from capcut_parser import drafts_under, parse_draft
from config import ELIMINATION_FPS, SAMPLE_FPS
from cut_gaps import find_cut_gaps
from dataset_builder import build_dataset
from enhanced_highlights import enhance_highlights, validate_matches
from highlight_candidates import analyze_highlights, compare_edits
from match_tracker import MatchTracker
from overwatch_hud_events import HUD_FPS, scan_match_hud
from respawn_cuts import build_respawn_report
from review_server import DEFAULT_RESULTS, run_review
from respawn_hud import RESPAWN_FPS, scan_respawns
from rough_audio import scan_scope_audio
from rough_cut import compare_rough_cut, compare_visual_review, plan_rough_cut, scope_identity, source_scope
from visual_reactions import (
    FACECAM_CROP, VISUAL_FPS, VISUAL_RULE_VERSION, scan_visual, validate_crop, visual_windows,
)
from screen_detector import ScreenDetector, setup_vision
from video_reader import frames, video_duration


@contextmanager
def atomic_output(path: Path, protected=()):
    if any(path.resolve() == Path(item).resolve() for item in protected):
        raise ValueError(f"출력 경로가 입력 파일과 같습니다. {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            yield temp
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_json(path, data, protected=()):
    with atomic_output(path, protected) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def setup(_):
    for name in ("ffmpeg", "ffprobe", "swiftc"):
        if not shutil.which(name):
            raise ValueError(f"실행 도구를 찾을 수 없습니다. {name}")
    setup_vision()
    print("준비 완료. FFmpeg, FFprobe, Apple Vision 한국어 OCR")


def analyze(args):
    duration = video_duration(args.video)
    start = args.start
    end = min(args.end, duration) if args.end is not None else duration
    if not all(math.isfinite(value) for value in (args.fps, start, end)):
        raise ValueError("샘플링 FPS와 시간 범위는 유한한 숫자여야 합니다.")
    if not 0.2 <= args.fps <= 10 or not 0 <= start < end:
        raise ValueError("FPS는 0.2~10, 분석 시간은 0 ≤ 시작 < 종료로 지정하세요.")
    if args.detections and args.detections.resolve() == args.output.resolve():
        raise ValueError("--detections와 --output에는 서로 다른 파일 경로가 필요합니다.")

    tracker = MatchTracker()
    if args.detections:
        with atomic_output(args.detections, [args.video]) as debug:
            count = analyze_frames(args, tracker, start, end, debug)
    else:
        count = analyze_frames(args, tracker, start, end)

    matches = tracker.finish(end)
    results = dict(Counter(match["result"] for match in matches))
    write_json(args.output, {
        "video": str(args.video.resolve()), "duration_seconds": duration,
        "analysis_start": start, "analysis_end": end, "sample_fps": args.fps,
        "sample_count": count, "results": results, "matches": matches,
    }, [args.video])
    print(f"{len(matches)}경기 · 승 {results.get('win', 0)} · 패 {results.get('loss', 0)} "
          f"· 무승부 {results.get('draw', 0)} · 취소 {results.get('cancelled', 0)} "
          f"· 미확정 {results.get('unknown', 0)}")
    print(args.output.resolve())


def analyze_frames(args, tracker, start, end, debug=None):
    count = 0
    next_report = start + 60
    with ScreenDetector() as detector, frames(args.video, args.fps, start, end) as sampled:
        for time, frame in sampled:
            observation, lines = detector.detect(frame)
            tracker.observe(time, observation)
            count += 1
            if debug:
                debug.write(json.dumps({
                    "time": round(time, 6), "state": observation.state, "result": observation.result,
                    "color_confirmed": observation.color_confirmed,
                    "text": {name: [line["text"] for line in found] for name, found in lines.items()},
                }, ensure_ascii=False) + "\n")
            if time >= next_report:
                progress = 100 * (time - start) / (end - start)
                print(f"분석 중 {time:.0f}초 / {end:.0f}초 ({progress:.0f}%)", file=sys.stderr)
                next_report += 60
    return count


def extract(args):
    drafts = drafts_under(args.draft)
    projects, errors = [], []
    for draft in drafts:
        try:
            projects.append(parse_draft(draft))
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
            errors.append({"draft": str(draft), "error": str(error)})
    if args.draft.is_file():
        if errors:
            raise ValueError(errors[0]["error"])
        output = projects[0]
    else:
        output = {"projects": projects, "errors": errors}
    write_json(args.output, output, drafts)
    print(f"캡컷 프로젝트 {len(projects)}개 추출 · 실패 {len(errors)}개")
    print(args.output.resolve())
    return bool(errors)


def dataset(args):
    analysis = json.loads(args.matches.read_text(encoding="utf-8-sig"))
    project = parse_draft(args.draft)
    result = build_dataset(analysis, project, args.source_path, args.window)
    write_json(args.output, result, [args.matches, args.draft, analysis["video"]])
    selected = sum(row["selected"] for row in result["rows"])
    print(f"데이터셋 {len(result['rows'])}구간 · 편집에 사용 {selected}구간")
    print(args.output.resolve())


def highlights(args):
    analysis = json.loads(args.matches.read_text(encoding="utf-8-sig"))
    result = analyze_highlights(args.video, analysis, args.fps)
    protected = [args.video, args.matches]
    if args.draft:
        compare_edits(result, parse_draft(args.draft), args.source_path)
        protected.append(args.draft)
    write_json(args.output, result, protected)
    print(f"처치 알림 {result['notice_count']}회 · 컷 후보 {result['candidate_count']}개")
    if args.draft:
        overlap = result["capcut_overlap"]
        print(f"후보 {overlap['candidate_seconds']:.1f}초 중 캡컷과 겹침 "
              f"{overlap['overlap_seconds']:.1f}초")
    print(args.output.resolve())


def hud_identity(video, matches):
    stat = video.stat()
    return {
        "version": 1, "video": str(video.resolve()), "size": stat.st_size,
        "modified_ns": stat.st_mtime_ns, "fps": HUD_FPS,
        "matches": [[m["match_id"], m["start_time"], m["end_time"]] for m in matches],
    }


def enhance(args):
    baseline = json.loads(args.highlights.read_text(encoding="utf-8-sig"))
    analysis = json.loads(args.matches.read_text(encoding="utf-8-sig"))
    project = json.loads(args.capcut.read_text(encoding="utf-8-sig"))
    validate_matches(baseline, analysis)
    video = Path(baseline["video"])
    protected = [args.highlights, args.matches, args.capcut, baseline["video"], project["draft"]]
    identity = hud_identity(video, baseline["matches"])
    if args.hud_cache and args.hud_cache.resolve() == args.output.resolve():
        raise ValueError("HUD 캐시와 결과 출력 경로를 다르게 지정하세요.")
    if args.hud_cache and args.hud_cache.exists():
        cache = json.loads(args.hud_cache.read_text(encoding="utf-8-sig"))
        if cache["identity"] != identity:
            raise ValueError("HUD 캐시와 현재 영상 또는 분석 범위가 다릅니다.")
        events = cache["events"]
    else:
        events = {str(k): v for k, v in scan_match_hud(video, baseline["matches"]).items()}
        if args.hud_cache:
            write_json(args.hud_cache, {"identity": identity, "events": events}, protected)
    if args.hud_cache:
        protected.append(args.hud_cache)
    result = enhance_highlights(baseline, analysis, events, project)
    write_json(args.output, result, protected)
    summary = result["comparison"]
    print(f"후보 추가 길이 {summary['added_candidate_seconds']:.1f}초 · "
          f"경기 내 편집 구간 추가 포함 {summary['recovered_edit_seconds_in_matches']:.1f}초")


def audio_analysis(args):
    respawns = json.loads(args.respawns.read_text(encoding="utf-8-sig")) if args.respawns else None
    inputs = [args.video, args.model] + ([args.respawns] if args.respawns else [])
    if args.whisper_bin:
        inputs.append(args.whisper_bin)
    if any(args.output.resolve() == item.resolve() for item in inputs):
        raise ValueError("출력 경로가 입력 파일과 같습니다.")
    result = analyze_audio(args.video, args.model, args.whisper_bin, respawns, args.language)
    write_json(args.output, result, inputs)
    print(f"Whisper 전사 {len(result['speech'])}개 · 무음 {len(result['audio_silence'])}개 · "
          f"리액션 단서 {len(result['reaction_candidates'])}개")


def respawn_cuts(args):
    analysis = json.loads(args.matches.read_text(encoding="utf-8-sig"))
    capcut = json.loads(args.capcut.read_text(encoding="utf-8-sig")) if args.capcut else None
    markers = json.loads(args.reactions.read_text(encoding="utf-8-sig")) if args.reactions else []
    video = Path(analysis["video"])
    audio = json.loads(args.audio_features.read_text(encoding="utf-8-sig")) if args.audio_features else None
    if audio and (
        Path(audio["video"]).resolve() != video.resolve()
        or abs(audio["duration_seconds"] - analysis["duration_seconds"]) > 0.1
    ):
        raise ValueError("음성 특징의 원본 또는 길이가 경기 분석과 다릅니다.")
    duration = video_duration(video)
    if abs(duration - analysis["duration_seconds"]) > 0.1:
        raise ValueError("경기 분석의 영상 길이가 원본과 다릅니다.")
    matches = []
    for match in analysis["matches"]:
        start, end = match["start_time"], match["end_time"]
        if start is None or start == end or match["result"] == "cancelled":
            continue
        if not 0 <= start < end <= duration:
            raise ValueError("경기 시각이 원본 영상의 범위를 벗어났습니다.")
        matches.append(match)
    matches.sort(key=lambda match: match["start_time"])
    if not matches or any(a["end_time"] > b["start_time"] for a, b in zip(matches, matches[1:])):
        raise ValueError("서로 겹치지 않는 유효한 경기 분석 구간이 필요합니다.")

    protected = [args.matches, video]
    if capcut:
        protected += [args.capcut, capcut["draft"]]
    if args.reactions:
        protected.append(args.reactions)
    if args.audio_features:
        protected.append(args.audio_features)
    identity = respawn_identity(video, matches)
    if args.hud_cache and args.hud_cache.resolve() == args.output.resolve():
        raise ValueError("HUD 캐시와 결과 출력 경로를 다르게 지정하세요.")
    if args.hud_cache and args.hud_cache.exists():
        cache = json.loads(args.hud_cache.read_text(encoding="utf-8-sig"))
        if cache["identity"] != identity:
            raise ValueError("부활 대기 캐시와 영상 또는 범위가 다릅니다.")
        hud = cache["events"]
    else:
        hud = scan_respawns(video, matches)
        if args.hud_cache:
            write_json(args.hud_cache, {"identity": identity, "events": hud}, protected)
    if args.hud_cache:
        protected.append(args.hud_cache)

    result = build_respawn_report(
        analysis, matches, hud, capcut, markers,
        audio_markers=audio["reaction_candidates"] if audio else (),
        use_capcut_captions=not args.no_capcut_captions,
    )
    if args.audio_features:
        result["reaction_evidence"]["audio_features"] = str(args.audio_features.resolve())
    result["sample_fps"] = RESPAWN_FPS
    write_json(args.output, result, protected)
    print(f"부활 대기 {result['detected_intervals']}개 · {result['detected_seconds']:.1f}초, "
          f"보호 {result['protected_seconds']:.1f}초")


def respawn_identity(video, matches):
    return {**hud_identity(video, matches), "fps": RESPAWN_FPS, "kind": "respawn"}


def rough_cut(args):
    respawns = json.loads(args.respawns.read_text(encoding="utf-8-sig"))
    features = json.loads(args.audio_features.read_text(encoding="utf-8-sig")) if args.audio_features else None
    video = Path(respawns["video"])
    scope = source_scope(respawns)
    if not scope or scope[0][0] < 0 or scope[-1][1] > video_duration(video):
        raise ValueError("정리 범위가 비어 있거나 원본 길이를 벗어났습니다.")
    protected = [args.respawns, video]
    if args.audio_features:
        protected.append(args.audio_features)
    if args.draft:
        protected.append(args.draft)
    if args.audio_cache and args.audio_cache.resolve() == args.output.resolve():
        raise ValueError("정리 결과와 오디오 캐시 경로를 다르게 지정하세요.")
    if args.visual_cache:
        if not args.visual_review:
            raise ValueError("--visual-cache를 쓰려면 --visual-review도 지정하세요.")
        if args.visual_cache.resolve() in {args.output.resolve(),
                                          args.audio_cache.resolve() if args.audio_cache else None}:
            raise ValueError("결과, 오디오 캐시, 얼굴캠 캐시 경로를 다르게 지정하세요.")
    if args.chat_cache:
        if not args.chat_review:
            raise ValueError("--chat-cache를 쓰려면 --chat-review도 지정하세요.")
        others = [p.resolve() for p in (args.output, args.audio_cache, args.visual_cache) if p]
        if args.chat_cache.resolve() in others:
            raise ValueError("정리 결과와 각 캐시 경로는 서로 달라야 합니다.")
    if any(args.output.resolve() == Path(item).resolve() for item in protected):
        raise ValueError("정리 출력 경로가 입력 파일과 같습니다.")
    identity = scope_identity(video, scope)
    if args.audio_cache and args.audio_cache.exists():
        cache = json.loads(args.audio_cache.read_text(encoding="utf-8-sig"))
        if cache["identity"] != identity:
            raise ValueError("정리 오디오 캐시와 원본 또는 분석 범위가 다릅니다.")
        sweep = cache["audio"]
    else:
        sweep = scan_scope_audio(video, scope)
        if args.audio_cache:
            write_json(args.audio_cache, {"identity": identity, "audio": sweep}, protected)
    if args.audio_cache:
        protected.append(args.audio_cache)
    baseline = plan_rough_cut(respawns, sweep, features)
    project = parse_draft(args.draft) if args.draft else None
    result = baseline
    visual_cues = []
    if args.visual_review:
        crop = tuple(args.facecam)
        validate_crop(crop)
        visual_id = {**identity, "kind": "visual_pose", "fps": VISUAL_FPS, "pose_rule_version": VISUAL_RULE_VERSION, "crop": list(crop),
                     "exclusions": baseline["exclusion_candidates"]}
        if args.visual_cache and args.visual_cache.exists():
            cached_video = json.loads(args.visual_cache.read_text(encoding="utf-8-sig"))
            if cached_video["identity"] != visual_id:
                raise ValueError("얼굴캠 캐시와 원본, 후보 구간 또는 얼굴캠 좌표가 다릅니다.")
            visual = cached_video["visual"]
        else:
            visual = scan_visual(video, baseline, crop)
            if args.visual_cache:
                write_json(args.visual_cache, {"identity": visual_id, "visual": visual}, protected)
        if args.visual_cache:
            protected.append(args.visual_cache)
        result = plan_rough_cut(respawns, sweep, features, visual)
        visual_cues = visual["cues"]
        result["visual_scan"] = {key: value for key, value in visual.items() if key != "cues"}
    if args.chat_review:
        roi = tuple(args.chat_roi)
        validate_chat_roi(roi)
        windows = visual_windows(baseline)
        chat_id = {**identity, "kind": "chat_reactions", "rule_version": CHAT_RULE_VERSION,
                   "fps": CHAT_FPS, "roi": list(roi), "source_windows": windows}
        if args.chat_cache and args.chat_cache.exists():
            cache_chat = json.loads(args.chat_cache.read_text(encoding="utf-8-sig"))
            if cache_chat["identity"] != chat_id:
                raise ValueError("채팅 캐시와 원본, 채팅 영역 또는 검토 범위가 다릅니다.")
            chat = cache_chat["chat"]
        else:
            chat = scan_chat(video, baseline, windows, roi)
            if args.chat_cache:
                write_json(args.chat_cache, {"identity": chat_id, "chat": chat}, protected)
        if args.chat_cache:
            protected.append(args.chat_cache)
        audio_cues = features["reaction_candidates"] if features else []
        result["chat_review"] = chat
        result["high_priority_review"] = prioritize_review(
            chat["events"], visual_cues + sweep["review_cues"] + audio_cues,
        )
    if project:
        result["capcut_comparison"] = compare_rough_cut(result, project)
    if args.visual_review:
        if project:
            baseline["capcut_comparison"] = compare_rough_cut(baseline, project)
        result["visual_comparison"] = compare_visual_review(baseline, result)
    write_json(args.output, result, protected)
    report = result["summary"]
    print(f"제외 후보 {report['excluded_seconds']:.1f}초 · "
          f"제외 보류 및 검토 {report['review_held_seconds']:.1f}초 · "
          f"연장전 보호 {report['overtime_held_seconds']:.1f}초")


def missed(args):
    highlights_data = json.loads(args.highlights.read_text(encoding="utf-8-sig"))
    capcut_data = json.loads(args.capcut.read_text(encoding="utf-8-sig"))
    result = find_cut_gaps(highlights_data, capcut_data, args.match_ids)
    write_json(args.output, result, [args.highlights, args.capcut, result["video"], result["draft"]])
    print(f"후보 밖 편집 구간 {result['gap_count']}개 · {result['missed_seconds']:.1f}초")


def analyze_options(parser):
    parser.add_argument("--video", type=Path, required=True, help="원본 영상")
    parser.add_argument("--fps", type=float, default=SAMPLE_FPS, help="초당 샘플 수 (기본 2)")
    parser.add_argument("--start", type=float, default=0, help="분석 시작 위치 (원본 기준 초)")
    parser.add_argument("--end", type=float, help="분석 종료 위치 (원본 기준 초)")
    parser.add_argument("--detections", type=Path, help="프레임별 OCR 및 상태 로그 JSONL")
    parser.add_argument("--output", type=Path, default=Path("output/matches.json"))
    parser.set_defaults(run=analyze)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Overwatch 경기 및 캡컷 컷편집 분석")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("setup", help="로컬 OCR 도구 확인 및 빌드").set_defaults(run=setup)
    analyze_options(commands.add_parser("analyze", help="원본 영상에서 경기 구간과 승패 분석"))
    capcut = commands.add_parser("capcut", help="캡컷 프로젝트의 컷/자막/오디오 추출")
    capcut.add_argument("--draft", required=True, type=Path, help="캡컷 JSON 또는 프로젝트 상위 폴더")
    capcut.add_argument("--output", type=Path, default=Path("output/capcut.json"))
    capcut.set_defaults(run=extract)
    combine = commands.add_parser("dataset", help="경기 분석 결과와 캡컷 원본 사용 구간 결합")
    combine.add_argument("--matches", required=True, type=Path, help="analyze에서 생성한 JSON")
    combine.add_argument("--draft", required=True, type=Path, help="동일 영상의 캡컷 프로젝트 JSON")
    combine.add_argument("--source-path", help="캡컷에 기록된 원본 경로 직접 지정")
    combine.add_argument("--window", type=float, default=10, help="구간 최대 길이 (초)")
    combine.add_argument("--output", type=Path, default=Path("output/dataset.json"))
    combine.set_defaults(run=dataset)
    cuts = commands.add_parser("highlights", help="중앙 하단 처치 알림에서 전투 컷 후보 생성")
    cuts.add_argument("--video", type=Path, required=True, help="원본 영상")
    cuts.add_argument("--matches", type=Path, required=True, help="같은 원본의 경기 분석 JSON")
    cuts.add_argument("--draft", type=Path, help="겹침을 비교할 캡컷 프로젝트 JSON")
    cuts.add_argument("--source-path", help="캡컷에 기록된 원본 경로 직접 지정")
    cuts.add_argument("--fps", type=float, default=ELIMINATION_FPS, help="초당 샘플 수 (기본 5)")
    cuts.add_argument("--output", type=Path, default=Path("output/highlights.json"))
    cuts.set_defaults(run=highlights)
    extra = commands.add_parser("enhance-highlights", help="거점·전원 처치·경기 결과 화면으로 후보 보강")
    extra.add_argument("--highlights", type=Path, required=True, help="기존 자동 컷 후보 JSON")
    extra.add_argument("--matches", type=Path, required=True, help="같은 원본의 경기 분석 JSON")
    extra.add_argument("--capcut", type=Path, required=True, help="같은 원본의 캡컷 추출 JSON")
    extra.add_argument("--hud-cache", type=Path, help="거점 및 전원 처치 OCR 결과 캐시")
    extra.add_argument("--output", type=Path, default=Path("output/highlights-enhanced.json"))
    extra.set_defaults(run=enhance)
    gaps = commands.add_parser("missed", help="캡컷이 사용했지만 자동 후보에 없는 원본 구간 추출")
    gaps.add_argument("--highlights", type=Path, required=True, help="자동 컷 후보 JSON")
    gaps.add_argument("--capcut", type=Path, required=True, help="단일 프로젝트의 캡컷 추출 JSON")
    gaps.add_argument("--match-ids", type=int, nargs="+", help="비교할 경기 번호")
    gaps.add_argument("--output", type=Path, default=Path("output/missed.json"))
    gaps.set_defaults(run=missed)
    deaths = commands.add_parser("respawn-cuts", help="사망·부활 대기에서 제외 후보와 보호 구간 추출")
    deaths.add_argument("--matches", type=Path, required=True, help="원본 영상의 경기 분석 JSON")
    deaths.add_argument("--capcut", type=Path, help="자막 보호 및 편집 비교용 캡컷 추출 JSON")
    deaths.add_argument("--reactions", type=Path, help="원본 기준 시작·종료가 담긴 리액션 구간 JSON 배열")
    deaths.add_argument("--hud-cache", type=Path, help="사망·연장전 OCR 결과 캐시")
    deaths.add_argument("--output", type=Path, default=Path("output/respawn-cuts.json"))
    deaths.add_argument("--audio-features", type=Path, help="Whisper·음향 분석의 자동 리액션 JSON")
    deaths.add_argument("--no-capcut-captions", action="store_true", help="캡컷은 비교에만 사용")
    deaths.set_defaults(run=respawn_cuts)
    voice = commands.add_parser("audio-analysis", help="Whisper 전사, 무음 및 리액션 단서 추출")
    voice.add_argument("--video", type=Path, required=True, help="분석할 원본 MP4")
    voice.add_argument("--respawns", type=Path, help="부활 대기 주변으로 음성 분석 범위 제한")
    voice.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="whisper.cpp 모델")
    voice.add_argument("--whisper-bin", type=Path, help="whisper-cli 실행 파일의 경로")
    voice.add_argument("--language", default="ko", help="Whisper 입력 언어")
    voice.add_argument("--output", type=Path, default=Path("output/audio-features.json"))
    voice.set_defaults(run=audio_analysis)
    rough = commands.add_parser("rough-cut", help="원본 시간축 기준 1차 정리 및 검토 계획")
    rough.add_argument("--respawns", type=Path, required=True, help="사망·연장전 분석 결과 JSON")
    rough.add_argument("--audio-features", type=Path, help="기존 Whisper 리액션 결과 JSON")
    rough.add_argument("--draft", type=Path, help="비교할 캡컷 초안 원본 JSON")
    rough.add_argument("--audio-cache", type=Path, help="정리 범위 전체의 오디오 캐시 JSON")
    rough.add_argument("--output", type=Path, default=Path("output/rough-cut.json"))
    rough.add_argument("--visual-review", action="store_true", help="얼굴캠의 무음 리액션 검토 보류")
    rough.add_argument("--visual-cache", type=Path, help="얼굴캠 자세 분석 캐시")
    rough.add_argument("--facecam", nargs=4, type=int, default=FACECAM_CROP, metavar=("X", "Y", "W", "H"),
                       help="1920×1080 기준 얼굴캠 사각형 (기본 오른쪽 아래)")
    rough.add_argument("--chat-review", action="store_true", help="새 채팅과 표정·음성이 겹친 검토 우선순위 표시")
    rough.add_argument("--chat-cache", type=Path, help="새 채팅 반응 분석 캐시")
    rough.add_argument("--chat-roi", nargs=4, type=float, default=CHAT_ROI,
                       metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"), help="0~1 정규화 채팅 영역")
    rough.set_defaults(run=rough_cut)

    review = commands.add_parser("review", help="원본과 캡컷 구간을 비교하는 로컬 검토 화면")
    review.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="rough-cut.json 또는 결과 폴더")
    review.add_argument("--extra-results", type=Path, action="append", default=[],
                        help="기본 목록과 함께 열 추가 검토 결과")
    review.add_argument("--decisions-dir", type=Path, help="판정 JSON 저장 위치")
    review.add_argument("--port", type=int, default=8765, help="로컬 포트. 0은 자동 선택")
    review.add_argument("--open", action="store_true", dest="open_browser", help="브라우저에서 검토 화면 열기")
    review.set_defaults(run=run_review)

    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0].startswith("--video"):
        arguments.insert(0, "analyze")
    args = parser.parse_args(arguments)
    if not args.command:
        parser.print_help()
        return 0
    try:
        return int(args.run(args) or 0)
    except subprocess.CalledProcessError as error:
        print((error.stderr or str(error)).strip(), file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"오류 · {error}", file=sys.stderr)
    except KeyboardInterrupt:
        print("분석을 중단했습니다.", file=sys.stderr)
        return 130
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
