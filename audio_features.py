"""Find speech, quiet audio, and reaction cues from local video audio."""

import json
import math
import re
import shutil
import subprocess
import tempfile
import wave
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from capcut_parser import merge_intervals
from cut_gaps import subtract_intervals
from highlight_candidates import interval_seconds
from video_reader import video_duration

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / ".build"
CLASSIFIER_SOURCE = ROOT / "audio_classifier.swift"
CLASSIFIER = BUILD / "audio_classifier"
DEFAULT_MODEL = BUILD / "models" / "ggml-small-q5_1.bin"
SILENCE_DBFS = -42
MIN_SILENCE_SECONDS = 0.6
CONTEXT_SECONDS = 3
LAUGHTER_LABELS = {"laughter", "belly_laugh", "giggle"}
BURST_LABELS = {"shout", "yell", "gasp"}
BOILERPLATE = re.compile(r"구독.*좋아요|시청해\s*주셔서\s*감사")
REACTION_TEXT = re.compile(
    r"깜짝|뭐\s*야|어떻게|아깝|괜찮[아다]|할\s*만\s*해|오케이|말도\s*안|"
    r"놀랐|놀랬|대박|미쳤|아이고|어우|와[!,\s]|ㅋ{2,}"
)


def build_classifier():
    BUILD.mkdir(exist_ok=True)
    if CLASSIFIER.is_file() and CLASSIFIER.stat().st_mtime_ns >= CLASSIFIER_SOURCE.stat().st_mtime_ns:
        return
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        binary = Path(temp) / CLASSIFIER.name
        subprocess.run([
            "swiftc", "-O", "-module-cache-path", str(BUILD / "audio-module-cache"),
            str(CLASSIFIER_SOURCE), "-o", str(binary),
        ], check=True)
        binary.replace(CLASSIFIER)


def analysis_windows(duration, respawns=None):
    if respawns is None:
        spans = [[0.0, duration]]
    else:
        spans = merge_intervals(
            (max(0, wait["start_seconds"] - CONTEXT_SECONDS),
             min(duration, wait["end_seconds"] + CONTEXT_SECONDS))
            for match in respawns["matches"] for wait in match["respawn_intervals"]
        )
    # Bound temporary files and avoid Whisper's built-up context on long input.
    windows = []
    for start, end in spans:
        while start < end:
            stop = min(start + 30, end)
            windows.append([start, stop])
            start = stop
    return windows


def extract_audio(video, start, end, target):
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-i", str(video),
        "-t", str(end - start), "-map", "0:a:0", "-ar", "16000", "-ac", "1",
        "-c:a", "pcm_s16le", str(target),
    ], check=True)


def quiet_windows(wav_path, offset, end, minimum=MIN_SILENCE_SECONDS):
    cutoff = 32768 * 10 ** (SILENCE_DBFS / 20)
    threshold = cutoff * cutoff
    parts = []
    with wave.open(str(wav_path), "rb") as wav:
        rate = wav.getframerate()
        cursor = 0
        while block := wav.readframes(rate // 10):
            samples = array("h", block)
            start = offset + cursor / rate
            cursor += len(samples)
            stop = min(end, offset + cursor / rate)
            if sum(value * value for value in samples) <= threshold * len(samples):
                parts.append([start, stop])
    return [
        {"start_seconds": round(start, 6), "end_seconds": round(stop, 6)}
        for start, stop in merge_intervals(parts) if stop - start + 1e-6 >= minimum
    ]


def whisper_speech(data, start, end, sounds=()):
    result = []
    for row in data["transcription"]:
        text = row["text"].strip()
        if not re.search(r"[가-힣A-Za-z0-9]", text):
            continue
        if re.fullmatch(r"(?:\[[^\]]+\]|\([^()]+\))", text):
            continue
        left = start + row["offsets"]["from"] / 1000
        right = min(end, start + row["offsets"]["to"] / 1000)
        if right - left < 0.18:
            continue
        tokens = [token["p"] for token in row.get("tokens", [])
                  if token["text"].strip() and not token["text"].lstrip().startswith("[_")]
        confidence = mean(tokens) if tokens else None
        if confidence is not None and confidence < 0.36:
            continue
        if BOILERPLATE.search(text) and not any(
            cue["label"] == "speech" and cue["confidence"] >= 0.45
            and start + cue["start"] < right and start + cue["end"] > left
            for cue in sounds
        ):
            continue
        item = {"start_seconds": round(left, 6), "end_seconds": round(right, 6), "text": text}
        if confidence is not None:
            item["token_confidence"] = round(confidence, 3)
        result.append(item)
    return result


def acoustic_cues(rows, offset, end, labels, threshold):
    hits = []
    for row in rows:
        if row["label"] not in labels or row["confidence"] < threshold:
            continue
        # The classifier labels a 3-second window. Use its center as an
        # approximate cue rather than treating all three seconds as exact.
        middle = offset + (row["start"] + row["end"]) / 2
        stop = min(end, middle + 0.6)
        if stop > middle - 0.6:
            hits.append({"start_seconds": round(max(offset, middle - 0.6), 6),
                         "end_seconds": round(stop, 6), "confidence": round(row["confidence"], 3),
                         "label": row["label"]})
    return hits


def label_reactions(speech, laugh, bursts):
    events = [{"start_seconds": e["start_seconds"], "end_seconds": e["end_seconds"],
               "evidence": "laughter", "confidence": e["confidence"]} for e in laugh]
    for segment in speech:
        start, end = segment["start_seconds"], segment["end_seconds"]
        acoustic = any(b["start_seconds"] < end and b["end_seconds"] > start for b in bursts)
        if REACTION_TEXT.search(segment["text"]) or acoustic:
            events.append({
                "start_seconds": start, "end_seconds": end, "text": segment["text"],
                "evidence": "whisper_and_vocal_burst" if acoustic else "whisper_expression",
            })
    return sorted(events, key=lambda cue: (cue["start_seconds"], cue["end_seconds"]))


def analyze_audio(video, model, whisper_bin=None, respawns=None, language="ko"):
    duration = video_duration(video)
    if respawns is not None and (
        Path(respawns["video"]).resolve() != video.resolve()
        or abs(respawns["duration_seconds"] - duration) > 0.1
    ):
        raise ValueError("부활 대기 분석과 오디오 원본이 다릅니다.")
    executable = whisper_bin or (BUILD / "whisper-cli" if (BUILD / "whisper-cli").is_file()
                                 else shutil.which("whisper-cli"))
    if not executable:
        raise ValueError("whisper-cli가 필요합니다. README의 로컬 음성 분석 설정을 확인하세요.")
    if not model.is_file():
        raise ValueError("Whisper 모델 파일이 없습니다. --model로 모델 경로를 지정하세요.")
    build_classifier()

    windows = analysis_windows(duration, respawns)
    speeches, quiet, laughs, bursts = [], [], [], []
    with tempfile.TemporaryDirectory(prefix="auto-cut-audio-") as temp:
        files = [Path(temp) / f"{i:04}.wav" for i in range(len(windows))]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda params: extract_audio(video, *params[0], params[1]),
                          zip(windows, files, strict=True)))
        for first in range(0, len(files), 24):
            chunk = files[first:first + 24]
            subprocess.run([
                str(executable), "-m", str(model), "-l", language, "-t", "4", "-np", "-ojf",
                *[str(path) for path in chunk],
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            sound = json.loads(subprocess.check_output([str(CLASSIFIER), *map(str, chunk)]))
            for path, (start, end), entry in zip(chunk, windows[first:first + 24], sound, strict=True):
                if entry["path"] != str(path):
                    raise ValueError("음향 분류 결과 순서가 입력 파일과 다릅니다.")
                transcript = json.loads(Path(str(path) + ".json").read_text())
                speeches.extend(whisper_speech(transcript, start, end, entry["cues"]))
                quiet.extend(quiet_windows(path, start, end))
                laughs.extend(acoustic_cues(entry["cues"], start, end, LAUGHTER_LABELS, 0.55))
                bursts.extend(acoustic_cues(entry["cues"], start, end, BURST_LABELS, 0.66))

    speech_intervals = merge_intervals((e["start_seconds"], e["end_seconds"]) for e in speeches)
    gaps = subtract_intervals(merge_intervals(windows), speech_intervals)
    reactions = label_reactions(speeches, laughs, bursts)
    return {
        "video": str(video.resolve()), "duration_seconds": duration, "language": language,
        "whisper_model": model.name, "analyzed_source_seconds": interval_seconds(windows),
        "analysis_windows": windows, "speech": speeches,
        "audio_silence": quiet, "silence_threshold_dbfs": SILENCE_DBFS,
        "no_transcript_intervals": [
            {"start_seconds": round(a, 6), "end_seconds": round(b, 6)}
            for a, b in gaps if b - a >= 1
        ],
        "laughter_cues": laughs, "vocal_burst_cues": bursts,
        "reaction_candidates": reactions,
    }
