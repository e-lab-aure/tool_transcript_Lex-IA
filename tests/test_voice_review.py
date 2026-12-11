import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

import app
from voice_review import review_voices


def turn(start, end, speaker):
    return {"start": start, "end": end, "speaker": speaker}


def encode(waveforms):
    levels = waveforms.numpy().mean(axis=(1, 2))
    polarity = levels > 0
    vectors = np.column_stack((polarity, ~polarity)).astype(np.float32)
    vectors[levels < -0.3] = (0.6, 0.8)
    return vectors


def recording(path, seconds, first_voice, uncertain=()):
    samples = np.full(seconds * 16000, -0.25, dtype=np.float32)
    for start, end in first_voice:
        samples[start * 16000:end * 16000] = 0.25
    for start, end in uncertain:
        samples[start * 16000:end * 16000] = -0.4
    sf.write(path, samples, 16000)


class VoiceReviewTests(unittest.TestCase):
    def test_review_compares_independent_clips_and_preserves_original_job(self):
        source_id, analysis_id = str(uuid.uuid4()), str(uuid.uuid4())
        source = app._new_job()
        source.update(status="done", rediarize_available=True)
        analysis = app._new_job(kind="rediarization")
        analysis.update(
            source_job_id=source_id, status="done", diarized=True,
            speakers=[{"id": "a", "clip_start": 0, "clip_end": 7}, {"id": "b", "clip_start": 15, "clip_end": 22}],
            diarization_raw_turns=[turn(0, 7, "a"), turn(12, 15, "a"), turn(15, 22, "b"), turn(25, 28, "b"),
                                   turn(30, 33, "a"), turn(34, 40, "a"), turn(34, 34.4, "b"), turn(41, 44, "a")],
            diarization_overlaps=[{"start": 34, "end": 34.4}],
            segments=[{"start": 30.6, "end": 31.4, "speaker_id": "a", "text": "Propos de B."},
                      {"start": 34, "end": 40, "speaker_id": "a", "text": "Paroles simultanées."},
                      {"start": 41, "end": 44, "speaker_id": "a", "text": "Attribution incertaine."}],
        )
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / source_id
            directory.mkdir()
            audio = directory / app.VOICE_FILE
            recording(audio, 44, [(0, 7), (12, 15), (34, 40)], uncertain=[(41, 44)])
            with (patch.object(app, "JOB_ROOT", Path(root)),
                  patch.object(app, "jobs", {source_id: source, analysis_id: analysis}),
                  patch.object(app, "finished_at", {}),
                  patch.object(app, "_get_diarization_pipeline", return_value=SimpleNamespace(_embedding=encode))):
                client = app.app.test_client()
                url = f"/review-voices/{source_id}"
                self.assertEqual(client.post(f"/review-voices/{analysis_id}", json={"analysis_id": source_id}).status_code, 404)
                self.assertEqual(client.post(url, json={"analysis_id": analysis_id, "confirmed": ["c"]}).status_code, 400)
                response = client.post(url, json={"analysis_id": analysis_id, "confirmed": ["a"]})
                self.assertEqual(response.status_code, 200, response.json)
                check_id = response.json["job_id"]
                app.transcription_queue.join()
                path = f"/status/{check_id}"
                job = client.get(path).json
                self.assertEqual(job["status"], "done", job)
                self.assertNotIn("voice_review", client.get(path + "?summary=1").json)
                result = job["voice_review"]
                self.assertEqual(result["checked_passages"], 2)
                self.assertEqual(result["reference_speakers"], ["a", "b"])
                self.assertEqual(result["uncertain_passages"], [{"index": 2, "from": "a"}])
                suggestion, = result["suggestions"]
                self.assertEqual((suggestion["kind"], suggestion["index"], suggestion["from"], suggestion["to"]),
                                 ("passage", 0, "a", "b"))
                self.assertLessEqual(suggestion["reference"]["end"], 28)
                self.assertEqual(analysis["segments"][0]["speaker_id"], "a")
                self.assertTrue(audio.exists())
                self.assertFalse((Path(root) / check_id / "source.wav").exists())

    def test_merge_requires_corroboration_without_simultaneous_speech(self):
        analysis = {
            "speakers": [{"id": "a"}, {"id": "b"}], "segments": [],
            "diarization_raw_turns": [turn(0, 7, "a"), turn(8, 15, "b")], "diarization_overlaps": [],
        }
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "source.wav"
            recording(audio, 15, [(0, 15)])
            result = review_voices(audio, analysis, set(), encode)
            self.assertEqual([item["kind"] for item in result["suggestions"]], ["merge"])
            analysis["diarization_raw_turns"][1]["start"] = 6.5
            analysis["diarization_overlaps"] = [{"start": 6.5, "end": 7}]
            result = review_voices(audio, analysis, set(), encode)
            self.assertEqual(result["reference_speakers"], ["a", "b"])
            self.assertEqual(result["suggestions"], [])
