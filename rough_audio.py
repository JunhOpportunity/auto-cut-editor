"""Scan an entire rough-cut scope for quiet audio and acoustic review markers."""

from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from audio_features import (
    BURST_LABELS, CLASSIFIER, LAUGHTER_LABELS, acoustic_cues,
    build_classifier, extract_audio, quiet_windows,
)
from capcut_parser import merge_intervals

CHUNK_SECONDS = 180
MIN_CUT_SILENCE = 1.5
SILENCE_EDGE = 0.2
LAUGH_SCORE = 0.55
BURST_SCORE = 0.66


def select_silence(quiet):
    return [
        [round(start + SILENCE_EDGE, 6), round(end - SILENCE_EDGE, 6)]
        for start, end in merge_intervals(quiet)
        if end - start + 1e-6 >= MIN_CUT_SILENCE
    ]


def scan_scope_audio(video, scope):
    build_classifier()
    spans = [
        [left, min(left + CHUNK_SECONDS, stop)]
        for start, stop in scope
        for left in (start + i * CHUNK_SECONDS for i in range(
            int((stop - start) // CHUNK_SECONDS) + 1
        ))
        if left < stop
    ]
    quiet, review = [], []
    with TemporaryDirectory(prefix="auto-cut-rough-audio-") as folder:
        files = [Path(folder) / f"{i:04}.wav" for i in range(len(spans))]
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda job: extract_audio(video, *job[0], job[1]),
                          zip(spans, files, strict=True)))

        for path, (start, end) in zip(files, spans, strict=True):
            quiet.extend(
                [row["start_seconds"], row["end_seconds"]]
                for row in quiet_windows(path, start, end, minimum=0)
            )

        # The native analyzer batches media without loading the original video into memory.
        for first in range(0, len(files), 8):
            chunk = files[first:first + 8]
            result = json.loads(subprocess.check_output([str(CLASSIFIER), *map(str, chunk)]))
            for path, (start, end), entry in zip(chunk, spans[first:first + 8], result, strict=True):
                if entry["path"] != str(path):
                    raise ValueError("음향 분류 결과와 입력 순서가 다릅니다.")
                for name, labels, threshold in (
                    ("laughter", LAUGHTER_LABELS, LAUGH_SCORE),
                    ("vocal_burst", BURST_LABELS, BURST_SCORE),
                ):
                    review.extend(
                        {**cue, "evidence": name}
                        for cue in acoustic_cues(entry["cues"], start, end, labels, threshold)
                    )
    return {"silence_cut_intervals": select_silence(quiet), "review_cues": review}
