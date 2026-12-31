"""Offer short, evidence-backed scenes from defeated games for manual approval."""

from pathlib import Path

from capcut_parser import merge_intervals
from clip_evidence import signal
from cut_gaps import subtract_intervals
from flow_budget import Scores
from highlight_candidates import intersection, interval_seconds
from objective_flow import activity, marked_fraction, mean_activity
from scene_rank import raw_rank, scene_vectors
from style_refine import join_source, make_features, score_windows

WINDOW = 15
STEP = 5
MAX_PER_GAME = 4
REACTIONS = {"laughter", "vocal_burst"}
LABELS = {
    "loss_combat_signal": "화면 움직임·거점 변화 기반 교전 추정",
    "laughter": "원본 오디오에서 웃음 감지",
    "vocal_burst": "원본 오디오에서 큰 발성 감지",
}


def loss_candidates(game, features, audio, marks, evidence, deaths, donor, model):
    start, end = game["start_time"], game["end_time"]
    windows = make_features(features, audio, start, end)
    if not windows:
        return []
    scored = score_windows(windows, donor["weights"], "context", 1)
    rank = Scores(raw_rank(scored, scene_vectors(windows, marks), model["weights"], model["mix"]))
    profile = activity(features, start, end)
    relevant = [row for row in evidence if row["start"] < end and row["end"] > start]
    candidates = []
    left = start
    while left + 8 <= end:
        right = min(end, left + WINDOW)
        span = [[left, right]]
        observed = [row for row in relevant if row["start"] < right and row["end"] > left]
        kinds = {row["kind"] for row in observed}
        motion = mean_activity(profile, left, right)
        hud, progress = marked_fraction(marks, left, right)
        combat = motion >= .63 and (max(hud, progress) >= .12 or motion >= .72)
        reaction = kinds & REACTIONS
        multikill = "multikill" in kinds
        mostly_waiting = interval_seconds(intersection(span, deaths)) > .35 * (right - left)
        if (reaction or multikill or combat) and (not mostly_waiting or reaction or multikill):
            quality = max(.92 if "laughter" in kinds else 0,
                          .82 if "vocal_burst" in kinds else 0,
                          .96 if multikill else 0, motion if combat else 0)
            signs = ["loss_review"] + sorted(reaction | ({"multikill"} if multikill else set()))
            if combat:
                signs.append("loss_combat_signal")
            signs.extend(sorted(kinds & {"chat_laughter", "chat_exclamation"}))
            candidates.append(dict(start_seconds=left, end_seconds=right, signs=signs, chat_events=[],
                                   priority="high", match_id=game["match_id"],
                                   model_score=.70 * rank.mean(span) + .30 * quality))
        left += STEP

    picks = []
    for row in sorted(candidates, key=lambda row: (-row["model_score"], row["start_seconds"])):
        if any(row["start_seconds"] < other["end_seconds"] and row["end_seconds"] > other["start_seconds"]
               for other in picks):
            continue
        picks.append(row)
        if len(picks) == MAX_PER_GAME:
            break
    return picks


def add_loss_review(plan, features, audio, hud, marks, donor, model):
    """Keep exclusion defaults intact while adding capped review-only clips."""
    join_source(features, audio)
    source = Path(plan["video"]).resolve()
    if source != Path(features["video"]).resolve() or plan["scope"] != [[0, features["duration_seconds"]]]:
        raise ValueError("패배 장면 검토에는 같은 원본의 전체 분석 결과가 필요합니다.")
    if source in {Path(row["video"]).resolve() for row in model["training"]}:
        raise ValueError("장면 모델의 학습 원본을 검증 대상으로 사용할 수 없습니다.")

    losses = [game for game in plan["matches"] if game["result"] == "loss"]
    evidence = list(plan.get("recommendation_evidence", []))
    reactions = [signal(row["evidence"], row["start_seconds"], row["end_seconds"], LABELS[row["evidence"]])
                 for row in audio["review_cues"] if row["evidence"] in REACTIONS]
    deaths = merge_intervals((row["start_seconds"], row["end_seconds"])
                             for game in hud["matches"] for row in game["respawn_intervals"])
    overtime = merge_intervals((row["start_seconds"], row["end_seconds"])
                                for game in hud["matches"] for row in game["overtime"])
    deaths = subtract_intervals(deaths, overtime)
    candidates = [row for game in losses for row in
                  loss_candidates(game, features, audio, marks, evidence + reactions, deaths, donor, model)]
    spans = merge_intervals((row["start_seconds"], row["end_seconds"]) for row in candidates)
    evidence.extend(row for row in reactions if intersection([[row["start"], row["end"]]], spans))
    evidence.extend(signal("loss_combat_signal", row["start_seconds"], row["end_seconds"],
                           LABELS["loss_combat_signal"])
                    for row in candidates if "loss_combat_signal" in row["signs"])
    return {**plan, "high_priority_review": plan["high_priority_review"] + candidates,
            "recommendation_evidence": evidence, "loss_review_candidates": candidates,
            "loss_review_training": [row["project"] for row in model["training"]],
            "policies": {**plan["policies"], "explicit_loss": "review_candidates_require_approval"}}
