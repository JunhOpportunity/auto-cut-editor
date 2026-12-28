"""Detect death, respawn and overtime HUD states from an Overwatch recording."""

import re
from concurrent.futures import ThreadPoolExecutor

from screen_detector import VisionOCR, compact
from video_reader import frames

RESPAWN_FPS = 1
RESPAWN_ROI = {
    "top": (0.39, 0, 1, 0.085),
    "left": (0, 0, 0.25, 0.10),
    "bottom": (0.39, 0.855, 0.61, 0.98),
}


def read_hud(lines):
    top = [compact(line["text"]) for line in lines.get("top", [])]
    left = [compact(line["text"]) for line in lines.get("left", [])]
    bottom = [compact(line["text"]) for line in lines.get("bottom", [])]
    signs = []
    if any(re.match(r"[부무]활대[기키]", text) for text in top):
        signs.append("respawn_countdown")
    if any(re.match(r"(?:내영웅[처치저]치|관전중)", text) for text in left):
        signs.append("death_or_spectate")
    if any(re.fullmatch(r"[처쳐]치영[상삼]", text) for text in bottom):
        signs.append("killcam")
    if any(re.fullmatch(r"추가시간", text) for text in top):
        signs.append("overtime")
    return signs


def hud_intervals(observations, end, fps=RESPAWN_FPS):
    intervals = {"respawn": [], "overtime": []}
    active = {}
    tick = 1 / fps

    def close(kind, run):
        if run["samples"] >= 2:
            intervals[kind].append({
                "start_seconds": round(run["first"], 6),
                "end_seconds": round(min(end, run["last"] + tick), 6),
                "evidence": sorted(run["evidence"]),
                "samples": run["samples"],
            })

    for timestamp, signs in observations:
        tags = {"respawn": set(signs) - {"overtime"}, "overtime": set(signs) & {"overtime"}}
        for kind, evidence in tags.items():
            run = active.get(kind)
            # Allow one missed OCR sample without splitting a HUD state.
            if run and timestamp - run["last"] > 2 * tick + 1e-6:
                close(kind, active.pop(kind))
                run = None
            if not evidence:
                continue
            if run is None:
                run = {"first": timestamp, "last": timestamp, "samples": 0, "evidence": set()}
                active[kind] = run
            run["last"] = timestamp
            run["samples"] += 1
            run["evidence"].update(evidence)

    for kind, run in active.items():
        close(kind, run)
    return intervals


def scan_match(video, match):
    with VisionOCR(RESPAWN_ROI) as ocr, frames(
        video, RESPAWN_FPS, match["start_time"], match["end_time"],
    ) as sampled:
        return hud_intervals(
            ((timestamp, read_hud(ocr.recognize(frame))) for timestamp, frame in sampled),
            match["end_time"],
        )


def scan_respawns(video, matches):
    if not matches:
        return {}
    with ThreadPoolExecutor(max_workers=min(5, len(matches))) as pool:
        results = pool.map(lambda match: scan_match(video, match), matches)
        return {str(match["match_id"]): result for match, result in zip(matches, results, strict=True)}
