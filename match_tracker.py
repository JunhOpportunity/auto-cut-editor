"""Debounce observations and track match boundaries on the source timeline."""

from config import CONFIRM_FRAMES, MAX_OBSERVATION_GAP_SECONDS, RESULT_WINDOW_SECONDS
from screen_detector import Detection


class MatchTracker:
    def __init__(self):
        self.matches = []
        self.active = None
        self.pending = None
        self.count = 0
        self.first_time = 0.0
        self.last_time = None
        self.phase = "UNKNOWN"

    def observe(self, time: float, detection: Detection):
        key = (detection.state, detection.result)
        gap = self.last_time is not None and time - self.last_time > MAX_OBSERVATION_GAP_SECONDS
        self.last_time = time
        if detection.state == "UNKNOWN":
            self.pending = None
            return
        if key != self.pending or gap:
            self.pending = key
            self.count = 0
            self.first_time = time
            self.color_confirmed = False
        self.count += 1
        self.color_confirmed |= detection.color_confirmed
        if self.count == CONFIRM_FRAMES:
            self._transition(self.first_time, detection.state, detection.result)
        elif self.count > CONFIRM_FRAMES and detection.result and detection.color_confirmed:
            last = self.matches[-1] if self.matches else None
            if last and detection.state in last["evidence"]:
                last["evidence"][detection.state]["color_confirmed"] = True

    def _transition(self, time, state, result):
        if state in ("QUEUE", "WARMUP"):
            if self.active:
                self._close(time, "unknown", state.lower())
            self.phase = state
            return

        if state in ("PLAYING", "HERO_SELECT"):
            if self.active:
                self.phase = state
                return
            # HUD can reappear briefly between a result banner and the rank screen.
            if state == "PLAYING":
                if self.phase == "WARMUP":
                    return
                if self.phase in ("BANNER", "ANNOUNCER_SUBTITLE", "RANK_RESULT", "CANCELLED"):
                    if time - self.matches[-1]["end_time"] <= RESULT_WINDOW_SECONDS:
                        return
            self.active = {
                "start_time": round(time, 6),
                "start_evidence": "hero_select" if state == "HERO_SELECT" else "first_hud",
            }
            self.phase = state
            return

        if not result or (self.phase == "WARMUP" and state != "RANK_RESULT"):
            return
        last = self.matches[-1] if self.matches else None
        elapsed = time - last["end_time"] if last else float("inf")
        previous_result = (
            not self.active and last and self.phase not in ("QUEUE", "WARMUP")
            and bool(last["evidence"])
            and (elapsed <= RESULT_WINDOW_SECONDS
                 or last["evidence"].get(state, {}).get("result") == result)
        )
        if state == "ANNOUNCER_SUBTITLE" and not (self.active or previous_result):
            return
        if previous_result:
            entry = last
        else:
            entry = self._close(time, result, state.lower())

        entry["evidence"].setdefault(state, {
            "time": round(time, 6), "result": result, "color_confirmed": False,
        })
        entry["evidence"][state]["color_confirmed"] |= self.color_confirmed
        signals = {item["result"] for item in entry["evidence"].values()}
        if len(signals) > 1:
            entry["result"] = "unknown"
            entry["verification"] = "conflict"
        elif "RANK_RESULT" in entry["evidence"] and (
            "BANNER" in entry["evidence"] or "ANNOUNCER_SUBTITLE" in entry["evidence"]
        ):
            entry["verification"] = "cross_checked"
        else:
            entry["verification"] = "single_screen"
        self.phase = state

    def _close(self, time, result, reason):
        start = self.active or {"start_time": None, "start_evidence": None}
        match = {
            "match_id": len(self.matches) + 1,
            **start,
            "end_time": round(time, 6),
            "result": result,
            "end_evidence": reason,
            "verification": "incomplete",
            "evidence": {},
        }
        self.matches.append(match)
        self.active = None
        return match

    def finish(self, time):
        if self.active:
            self._close(time, "unknown", "end_of_input")
        return self.matches
