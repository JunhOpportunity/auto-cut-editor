"""Build time-stamped explanations from observed game, chat and audio signals."""
import re
from collections import Counter

from chat_reactions import find_new_chat
from screen_detector import compact

MULTIKILL = re.compile(r"(?:[2-6]명동시[처저]치|[2-6]연속[처저]치)")
FALL = re.compile(r"(?:낙사|환경[처저]치)")

LABELS = {
    "laughter": "웃음 감지",
    "vocal_burst": "큰 발성·외침 감지",
    "round_transition": "라운드 전환 화면",
    "objective_progress": "거점 진행 변화",
    "objective_flow": "거점 진입·교전 흐름",
    "fight_candidate": "교전 후보",
    "overtime": "연장전 표시",
    "team_wipe": "전원 처치 알림",
    "match_result": "경기 결과 화면",
    "off_game_reaction": "경기 밖 리액션",
    "visual_surprise_candidate": "놀란 표정 후보",
    "visual_mouth_cover": "입 가리는 동작 후보",
    "visual_wide_mouth": "입을 크게 벌리는 표정 후보",
    "whisper_expression": "리액션 표현 감지",
    "whisper_and_vocal_burst": "리액션 표현과 큰 발성 감지",
}


def signal(kind, start, end, text=None):
    return {"kind":kind, "start":start, "end":end, "text":text or LABELS[kind]}


def observed_hud(records, duration):
    """Require two samples and count a persistent notice once."""
    active = {}
    evidence = []
    for time, lines in records:
        groups = {
            "multikill": [compact(row["text"]) for row in lines.get("clip_notice", [])],
            "fall": [compact(row["text"]) for row in lines.get("clip_death", [])],
        }
        for kind, words in groups.items():
            match = next((match for word in words if (match := (MULTIKILL if kind=="multikill" else FALL).search(word))), None)
            if not match:
                continue
            value = match[0]
            previous = active.get(kind)
            if previous and previous[0] == value and time - previous[1] <= 2.8:
                _, _, start, count = previous
                if count == 1:
                    match_text = (("낙사 HUD 표시" if value == "낙사" else "환경 처치 HUD 표시") if kind == "fall" else
                                  f"처치 HUD 표시 · {value[0]}인 " + ("동시 처치" if "동시" in value else "연속 처치"))
                    evidence.append(signal(kind,start,min(duration,time+1.3),match_text))
                active[kind] = (value,time,start,count+1)
            else:
                active[kind] = (value,time,time,1)
    return evidence


def collect_upload_evidence(records, analysis, speech=()):
    duration = analysis["duration_seconds"]
    evidence = []
    for match in analysis["matches"]:
        readings = [(t,lines) for t,lines in records if match["start_time"] <= t < match["end_time"]]
        evidence.extend(observed_hud(readings,duration))
        for event in find_new_chat((t,[line["text"] for line in lines.get("clip_chat", [])])
                                   for t,lines in readings):
            kind, time = event["evidence"], event["time"]
            text = "새 채팅 웃음 ㅋㅋㅋ" if kind=="chat_laughter" else "새 채팅 감탄"
            evidence.append(signal(kind,time,min(duration,time+.4),text))
    for row in speech:
        if row["text"].strip():
            evidence.append(signal("reaction_quote",row["start"],row["end"],row["text"].strip()[:145]))
    return evidence


class ClipEvidence:
    def __init__(self, report):
        self.events = list(report.get("recommendation_evidence", []))
        for key, spans in report.get("signals", {}).get("review", {}).items():
            if key in LABELS:
                self.events.extend(signal(key,a,b) for a,b in spans)
        self.chat = {}
        for event in report.get("chat_review", {}).get("events", []):
            self.chat[event["time"],event["evidence"]] = event
        for row in report.get("high_priority_review", []):
            for key in row.get("signs", []):
                if key in LABELS:
                    self.events.append(signal(key,row["start_seconds"],row["end_seconds"]))
            for event in row.get("chat_events", []):
                self.chat[event["time"],event["evidence"]] = event
        for row in self.events:
            if row["kind"] in ("chat_laughter","chat_exclamation"):
                self.chat[row["start"],row["kind"]] = {}

    def between(self, left, right):
        matched = {}
        for row in self.events:
            if row["start"] >= right or row["end"] <= left or row["kind"].startswith("chat_"):
                continue
            if row["kind"] == "reaction_quote":
                label = "리액션 근처 음성 전사 “" + row["text"] + "”"
            else:
                label = row["text"]
            previous = matched.get(label)
            if previous is None or row["start"] < previous["time"]:
                matched[label] = {"kind":row["kind"],"text":label,"time":max(left,row["start"])}
        counts = Counter(kind for time,kind in self.chat if left<=time<right)
        for kind,count in counts.items():
            if kind not in ("chat_laughter","chat_exclamation"):
                continue
            text = ("새 채팅 웃음 ㅋㅋㅋ " if kind=="chat_laughter" else "새 채팅 감탄 ") + str(count) + "건"
            matched[text] = {"kind":kind,"text":text,
                             "time":min(time for time,label in self.chat if label==kind and left<=time<right)}
        priority = {"reaction_quote":0,"fall":1,"multikill":1,"chat_laughter":2,"chat_exclamation":2}
        return sorted(matched.values(),key=lambda row:(priority.get(row["kind"],3),row["time"]))
