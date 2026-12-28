import tempfile
import unittest
import wave
from array import array
from pathlib import Path

from audio_features import acoustic_cues, analysis_windows, label_reactions, quiet_windows, whisper_speech
from respawn_cuts import match_protection


class AudioTests(unittest.TestCase):
    def test_respawn_windows_include_surrounding_context(self):
        report = {"matches": [{"respawn_intervals": [
            {"start_seconds": 2, "end_seconds": 5}, {"start_seconds": 7, "end_seconds": 9},
        ]}]}
        self.assertEqual(analysis_windows(20, report), [[0, 12]])

    def test_whisper_maps_local_offsets_and_ignores_unsupported_boilerplate(self):
        data = {"transcription": [
            {"text": "괜찮아", "offsets": {"from": 250, "to": 1500}},
            {"text": "구독과 좋아요 부탁드립니다", "offsets": {"from": 1500, "to": 2500}},
            {"text": "(놀람)", "offsets": {"from": 2500, "to": 3500}},
        ]}
        speech = whisper_speech(data, 100, 102)
        self.assertEqual(speech, [{"start_seconds": 100.25, "end_seconds": 101.5, "text": "괜찮아"}])
        self.assertEqual(label_reactions(speech, [], [])[0]["evidence"], "whisper_expression")

    def test_laughter_cue_protects_wait_without_caption(self):
        laughter = acoustic_cues(
            [{"label": "laughter", "confidence": .82, "start": 2, "end": 5}],
            100, 110, {"laughter"}, .55,
        )
        cue, = label_reactions([], laughter, [])
        self.assertEqual(cue["evidence"], "laughter")
        row = match_protection({"start_seconds": 100, "end_seconds": 110}, [], [], [],
                               [[cue["start_seconds"], cue["end_seconds"]]])
        self.assertEqual(row["exclude_candidates"], [[100, 100.9], [106.1, 110]])
        self.assertIn("audio_reaction", row["protection"])

    def test_quiet_detector_uses_audio_levels_not_text_gaps(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sample.wav"
            with wave.open(str(p), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(array("h", [0] * 16000 + [2000] * 16000).tobytes())
            self.assertEqual(quiet_windows(p, 30, 32), [{"start_seconds": 30, "end_seconds": 31}])
