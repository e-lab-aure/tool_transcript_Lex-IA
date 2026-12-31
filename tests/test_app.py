import io
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
import wave
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from pyannote.core import Annotation, Segment

import app
import subtitles


def word(start, end, text):
    return SimpleNamespace(start=start, end=end, word=" " + text)


def sample_wav(seconds=1):
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(b"\0\0" * 16000 * seconds)
    return output.getvalue()


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()

    def test_health_reports_installed_ytdlp_version(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json["ytdlp_version"], version("yt-dlp"))

        with patch.object(app, "version", side_effect=PackageNotFoundError("yt-dlp")):
            health = self.client.get("/health")
        self.assertEqual(health.json["status"], "ok")
        self.assertIsNone(health.json["ytdlp_version"])

    def test_startup_ytdlp_update_uses_local_python_and_handles_timeout(self):
        with (patch.dict(app.os.environ, {"LEXIA_SKIP_YTDLP_UPDATE": "0"}),
              patch.object(app.sys, "base_prefix", "base-python"),
              patch.object(app.subprocess, "run", side_effect=subprocess.TimeoutExpired("pip", 60)) as run,
              patch.object(app.app.logger, "warning") as warning):
            app._update_ytdlp()

        command = run.call_args.args[0]
        self.assertEqual(command[:4], [app.sys.executable, "-m", "pip", "install"])
        self.assertIn("--upgrade", command)
        self.assertIn("yt-dlp[default,deno]", command)
        self.assertEqual(run.call_args.kwargs["timeout"], 60)
        warning.assert_called_once()
        self.assertEqual(self.client.get("/health").json["ytdlp_version"], version("yt-dlp"))

    def test_startup_ytdlp_update_respects_opt_out(self):
        with (patch.dict(app.os.environ, {"LEXIA_SKIP_YTDLP_UPDATE": "1"}),
              patch.object(app.subprocess, "run") as run):
            app._update_ytdlp()
        run.assert_not_called()

    def test_invalid_options_return_json_400(self):
        for payload in ([], {"url": None}, {"url": "https://example.org", "test_mode": "abc"},
                        {"url": "https://example.org", "diarize": "false"},
                        {"url": "https://example.org", "diarize": True, "min_speakers": 3,
                         "max_speakers": 2},
                        {"url": "https://example.org", "clip_start": 12, "clip_end": 12},
                        {"url": "https://example.org", "clip_start": 360000},
                        {"url": "https://example.org", "clip_end": 14401}):
            with self.subTest(payload=payload):
                response = self.client.post("/transcribe", json=payload)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.json)
        response = self.client.post("/download-video", json=["invalide"])
        self.assertEqual(response.status_code, 400)

    def test_speaker_options_reach_url_job(self):
        with patch.object(app, "_start_job", return_value=("", 200)) as submit:
            response = self.client.post("/transcribe", json={
                "url": "https://example.org/audio", "diarize": True, "max_speakers": 3,
                "clip_start": 60, "clip_end": 120,
            })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(submit.call_args.args[1][1]["speaker_options"], {"max_speakers": 3})
        self.assertEqual(submit.call_args.args[1][1]["clip_start"], 60)
        self.assertEqual(submit.call_args.args[1][1]["clip_end"], 120)

    def test_excerpt_is_trimmed_with_voice_detection_off_by_default(self):
        with tempfile.TemporaryDirectory() as root:
            with (patch.object(app, "JOB_ROOT", Path(root)),
                  patch.object(app, "_transcribe_words", return_value=[word(0.0, 1.9, "Extrait.")]),
                  patch.object(app, "diarize_audio") as diarize):
                response = self.client.post("/transcribe-file", data={
                    "file": (io.BytesIO(sample_wav(5)), "extrait.wav"), "language": "fr",
                    "preprocess": "false", "clip_start": "1", "clip_end": "3",
                })
                self.assertEqual(response.status_code, 200)
                job_id = response.json["job_id"]
                app.transcription_queue.join()
                status = self.client.get(f"/status/{job_id}").json
                self.assertEqual(status["status"], "done")
                self.assertEqual(status["source_range"], {"start": 1, "end": 3})
                self.assertEqual(status["duration_secs"], 2)
                self.assertEqual(status["segments"][0]["start"], 0)
                self.assertEqual((status["language"], status["model_used"]), ("fr", "Cohere Transcribe 2"))
                self.assertEqual(self.client.get(f"/voice-signatures/{job_id}").status_code, 404)
                diarize.assert_not_called()
                with patch.object(app, "JOB_TTL", 0):
                    app._purge_jobs()

    def test_sentence_cut_after_a_function_word_is_marked_interrupted(self):
        words = [word(i, i + 0.5, token) for i, token in enumerate(
            "j'ai mis par. Tu sais, c'est. Je viens avec. Du LA. Je te cache pas qu’. Fini.".split())]
        app._mark_interruptions(words)
        self.assertEqual("".join(w.word for w in words).strip(),
                         "j'ai mis par... Tu sais, c'est... Je viens avec. Du LA. Je te cache pas qu’... Fini.")

    def test_words_that_can_end_a_sentence_are_judged_by_the_word_before(self):
        complete = ("J'en ai parlé avec elle. C'est elle. Coupe le son. J'ai pas de sous. Ce sont les leurs. "
                    "Dis donc. Il entre. Elle.")
        cut = "Et elle. C'est son. Il y en a entre. Et donc. J'ai pensé à leurs."
        words = [word(i, i + 0.5, token) for i, token in enumerate(f"{complete} {cut}".split())]
        app._mark_interruptions(words)
        self.assertEqual("".join(w.word for w in words).strip(),
                         complete + " Et elle... C'est son... Il y en a entre... Et donc... J'ai pensé à leurs...")

    def test_automatic_language_marks_interruptions_only_on_french(self):
        def tokens(text):
            return [word(i, i + 0.5, token) for i, token in enumerate(text.split())]

        self.assertTrue(app._looks_french(tokens("Je pense que c'est le bon moment pour la.")))
        self.assertFalse(app._looks_french(tokens("I think that is the right time. Tell me. Come on.")))
        self.assertFalse(app._looks_french(tokens("Tell me. Come on.")))

    def test_page_offers_exactly_the_supported_languages(self):
        page = Path(app.__file__).with_name("static").joinpath("index.html").read_text(encoding="utf-8")
        select = page.split('<select id="lang-select">', 1)[1].split("</select>", 1)[0]
        self.assertEqual(set(re.findall(r'value="(\w+)"', select)), set(app.SUPPORTED_LANGUAGES))

    def test_player_page_embeds_audio_words_and_safe_text(self):
        import base64

        job_id = "00000000-0000-4000-8000-000000000002"
        with tempfile.TemporaryDirectory() as root, patch.object(app, "JOB_ROOT", Path(root)):
            directory = app._job_directory(job_id)
            directory.mkdir()
            sf.write(directory / app.VOICE_FILE, np.zeros(16000 * 2, dtype="int16"), 16000)
            (directory / app.WORDS_FILE).write_text(json.dumps(
                [[0.0, 0.4, " Bonjour"], [0.5, 0.9, " Alice."], [1.0, 1.2, " Ouais."], [1.3, 1.9, " Salut."]]),
                encoding="utf-8")
            job = app._new_job("Réunion </script>")
            job.update(status="done", duration_secs=2)
            app.jobs[job_id] = job
            segments = [
                {"start": 0.0, "end": 0.9, "text": "Bonjour Alice.", "speaker": "Alice"},
                {"start": 1.3, "end": 1.9, "text": "Salut </script><b>.", "speaker": "Bob", "simultaneous": True},
            ]
            try:
                self.assertEqual(self.client.post(f"/export-player/{job_id}", json={"segments": "x"}).status_code, 400)
                response = self.client.post(f"/export-player/{job_id}", json={"segments": segments})
                self.assertEqual(response.status_code, 200)
                page = response.data.decode("utf-8")
                response.close()
            finally:
                app.jobs.pop(job_id, None)
        self.assertEqual(page.count("</script>"), 4)  # seulement les quatre balises de la page
        self.assertIn("function clerkTranscript", page)  # meme compte rendu que LEX-IA
        self.assertIn("<title>Réunion &lt;/script&gt;</title>", page)
        data = json.loads(page.split('id="lexia-data">', 1)[1].split("</script>", 1)[0])
        self.assertEqual(data["segments"][0]["words"], [[0.0, 0.4, "Bonjour"], [0.5, 0.9, "Alice."]])
        self.assertNotIn("words", data["segments"][1])  # texte modifie : le passage entier reste cliquable
        self.assertEqual(data["segments"][1]["text"], "Salut </script><b>.")
        audio = base64.b64decode(page.split('id="lexia-audio">', 1)[1].split("</script>", 1)[0])
        self.assertEqual(audio[4:8], b"ftyp")  # M4A, lu par tous les navigateurs

    def test_voice_clips_keep_only_solo_sentences_of_the_voice(self):
        tokens = ("Bonjour je suis Alice et je parle seule. Ici Bob coupe. "
                  "Puis je reprends une phrase assez longue. Court.").split()
        words = [word(i * 0.5, i * 0.5 + 0.4, token) for i, token in enumerate(tokens)]
        turns = [{"start": 0, "end": 4.5, "speaker": "A"}, {"start": 4.5, "end": 6, "speaker": "B"},
                 {"start": 6, "end": 30, "speaker": "A"}]
        # Bob parle aussi brievement par-dessus "phrase" : ce passage est exclu, chevauchement compris.
        raw = turns + [{"start": 8.0, "end": 8.4, "speaker": "B"}]
        clips = app._voice_clips(words, turns, raw, {"A"})
        # Apres Bob, il ne reste que "reprends une" loin de toute autre voix : moins de 2 s, donc ecarte.
        self.assertEqual([text for _, _, text in clips], ["Bonjour je suis Alice et je parle seule."])
        self.assertEqual([text for _, _, text in app._voice_clips(words, turns, raw, {"A", "B"})][1],
                         "Ici Bob coupe. Puis je reprends une phrase assez longue.")

    def test_voice_samples_archive_is_ljspeech_at_original_rate(self):
        import zipfile

        job_id = "00000000-0000-4000-8000-000000000001"
        with tempfile.TemporaryDirectory() as root, patch.object(app, "JOB_ROOT", Path(root)):
            directory = app._job_directory(job_id)
            directory.mkdir()
            sf.write(directory / app.VOICE_FILE, np.zeros(44100 * 20, dtype="int16"), 44100)
            tokens = "Voici une première phrase. Et une seconde phrase plus longue.".split()
            (directory / app.WORDS_FILE).write_text(app.json.dumps(
                [[i * 0.6, i * 0.6 + 0.5, " " + token] for i, token in enumerate(tokens)]), encoding="utf-8")
            job = app._new_job("Réunion")
            job.update(status="done", diarized=True, speakers=[{"id": "A", "label": "Locuteur 1"}],
                       diarization_turns=[{"start": 0, "end": 20, "speaker": "A"}],
                       diarization_raw_turns=[{"start": 0, "end": 20, "speaker": "A"}])
            app.jobs[job_id] = job
            try:
                self.assertEqual(self.client.get(f"/voice-samples/{job_id}?voices=Z").status_code, 400)
                response = self.client.get(f"/voice-samples/{job_id}?voices=A&name=Élise/../x")
                self.assertEqual(response.status_code, 200)
                archive = zipfile.ZipFile(io.BytesIO(response.data))
                names = sorted(archive.namelist())
                self.assertTrue(all(name.startswith("Élise_x/") for name in names))
                self.assertIn("Élise_x/wavs/Élise_x_0002.wav", names)
                self.assertEqual(archive.read("Élise_x/metadata.csv").decode().splitlines()[0],
                                 "Élise_x_0001|Voici une première phrase.|Voici une première phrase.")
                self.assertEqual(sf.info(io.BytesIO(archive.read("Élise_x/reference.wav"))).samplerate, 44100)
                response.close()
            finally:
                app.jobs.pop(job_id, None)

    def test_finished_job_survives_a_server_restart(self):
        with tempfile.TemporaryDirectory() as root:
            with (patch.object(app, "JOB_ROOT", Path(root)),
                  patch.object(app, "_transcribe_words", return_value=[word(0.0, 1.9, "Conservé.")])):
                job_id = self.client.post("/transcribe-file", data={
                    "file": (io.BytesIO(sample_wav(2)), "court.wav"), "language": "fr", "preprocess": "false",
                }).json["job_id"]
                app.transcription_queue.join()
                before = self.client.get(f"/status/{job_id}").json
                # Sans detection des voix aussi, seul voice.flac est garde, et il suffit a tout.
                self.assertTrue(before["audio_available"] and before["rediarize_available"])
                self.assertEqual(sorted(path.name for path in (Path(root) / job_id).iterdir()),
                                 [app.RESULT_FILE, app.VOICE_FILE, app.WORDS_FILE])
                for store in (app.jobs, app.finished_at, app._speaker_clips):
                    store.pop(job_id, None)
                self.assertEqual(self.client.get(f"/status/{job_id}").status_code, 404)
                # Un chemin modifie dans le resultat enregistre ne fait pas sortir de son dossier.
                outside = Path(root) / "ailleurs.mp3"
                outside.write_bytes(b"x")
                result_file = Path(root) / job_id / app.RESULT_FILE
                saved = json.loads(result_file.read_text(encoding="utf-8"))
                saved["files"]["clips"] = {"X": str(outside)}
                result_file.write_text(json.dumps(saved), encoding="utf-8")

                self.assertEqual(app._restore_results(), 1)
                after = self.client.get(f"/status/{job_id}").json
                self.assertEqual((after["status"], after["transcript"]), ("done", "Conservé."))
                self.assertTrue(after["audio_available"] and after["rediarize_available"])
                self.assertEqual(app._speaker_clips[job_id], {})
                with self.client.get(f"/download-audio/{job_id}") as audio:
                    self.assertEqual((audio.status_code, audio.mimetype), (200, "audio/flac"))
                with patch.object(app, "JOB_TTL", 0):
                    app._purge_jobs()

    def test_audio_job_passes_speaker_count_and_expires(self):
        exclusive = Annotation()
        exclusive[Segment(0.0, 7.0)] = "SPEAKER_00"
        raw = exclusive.copy()
        raw[Segment(0.2, 0.5)] = "SPEAKER_01"
        output = SimpleNamespace(speaker_diarization=raw, exclusive_speaker_diarization=exclusive,
                                 speaker_embeddings=np.array([[3, 4], [4, 3]], dtype=float))
        diarize = Mock(return_value=output)
        with tempfile.TemporaryDirectory() as root:
            with (patch.object(app, "JOB_ROOT", Path(root)),
                  patch.object(app, "_transcribe_words", return_value=[word(0.0, 0.7, "Bonjour.")]),
                  patch.object(app, "_get_diarization_pipeline", return_value=diarize)):
                response = self.client.post("/transcribe-file", data={
                    "file": (io.BytesIO(sample_wav(7)), "essai.wav"), "language": "fr",
                    "preprocess": "false", "diarize": "true", "num_speakers": "2",
                })
                self.assertEqual(response.status_code, 200)
                job_id = response.json["job_id"]
                app.transcription_queue.join()
                status = self.client.get(f"/status/{job_id}").json
                self.assertEqual(status["status"], "done", status)
                self.assertEqual(status["segments"][0]["speaker_id"], "SPEAKER_00")
                self.assertEqual(status["speakers"][0]["excerpt"], "Bonjour.")
                self.assertEqual(status["speakers"][0]["clip_start"], 0.5)
                self.assertEqual(diarize.call_args.kwargs, {"num_speakers": 2})
                self.assertEqual(status["diarization_raw_turns"][1],
                                 {"start": 0.2, "end": 0.5, "speaker": "SPEAKER_01"})
                self.assertEqual(status["diarization_overlaps"], [{"start": 0.2, "end": 0.5}])
                signature = self.client.get(f"/voice-signatures/{job_id}")
                self.assertEqual(signature.headers["Cache-Control"], "no-store")
                self.assertEqual(signature.json["model"], app.VOICE_VECTOR_MODEL)
                self.assertEqual(signature.json["voices"], {"SPEAKER_00": [0.6, 0.8]})
                self.assertNotIn("voices", status)
                summary = self.client.get(f"/status/{job_id}?summary=1").json
                for field in ("transcript", "diarization_turns", "diarization_raw_turns", "diarization_overlaps"):
                    self.assertNotIn(field, summary)
                logs = self.client.get(f"/logs/{job_id}?since=0").json
                self.assertTrue(logs["logs"])
                self.assertEqual(self.client.get(f"/logs/{job_id}?since={logs['next']}").json["logs"], [])
                with self.client.get(f"/download-audio/{job_id}") as audio:
                    self.assertEqual(audio.status_code, 200)
                with self.client.get(f"/speaker-audio/{job_id}/SPEAKER_00") as clip:
                    self.assertEqual(clip.status_code, 200)
                with patch.object(app, "JOB_TTL", 0):
                    app._purge_jobs()
                self.assertFalse((Path(root) / job_id).exists())
                self.assertEqual(self.client.get(f"/status/{job_id}").status_code, 404)
                self.assertEqual(self.client.get(f"/voice-signatures/{job_id}").status_code, 404)

    def test_voice_detection_failure_preserves_transcript_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as root:
            with (patch.object(app, "JOB_ROOT", Path(root)),
                  patch.object(app, "_transcribe_words", return_value=[word(0.0, 0.7, "Bonjour.")]) as asr,
                  patch.object(app, "diarize_audio", side_effect=RuntimeError("Modèle indisponible")) as diarize,
                  patch.object(app.app.logger, "exception")):
                response = self.client.post("/transcribe-file", data={
                    "file": (io.BytesIO(sample_wav()), "essai.wav"), "language": "fr",
                    "preprocess": "false", "diarize": "true",
                })
                self.assertEqual(response.status_code, 200)
                job_id = response.json["job_id"]
                path = f"/status/{job_id}"
                app.transcription_queue.join()
                original = self.client.get(path).json
                self.assertEqual(original["status"], "done")
                self.assertEqual(original["transcript"], "Bonjour.")
                self.assertEqual(original["segments"][0]["end"], 0.7)
                self.assertFalse(original["diarized"])
                self.assertIsNone(original["diarization_raw_turns"])
                self.assertEqual(original["diarization_overlaps"], [])
                self.assertTrue(original["rediarize_available"])
                self.assertIn("relancez-la", original["diarization_warning"])

                response = self.client.post(f"/rediarize/{job_id}", json={"num_speakers": 1})
                self.assertEqual(response.status_code, 200)
                app.transcription_queue.join()
                retry = self.client.get(f"/status/{response.json['job_id']}").json
                self.assertEqual(retry["status"], "error")
                self.assertIn("réglages avancés", retry["error"])
                self.assertEqual(self.client.get(path).json, original)
                asr.assert_called_once()
                self.assertEqual(diarize.call_count, 2)
                with patch.object(app, "JOB_TTL", 0):
                    app._purge_jobs()

    def test_live_dictation_returns_requested_language(self):
        with (patch.object(app, "_transcribe_words", return_value=[word(0, 0.5, "Bonjour."), word(0.6, 1, "Merci.")]),
              tempfile.TemporaryDirectory() as root, patch.object(app, "JOB_ROOT", Path(root))):
            response = self.client.post("/api/transcribe-live", data={
                "audio": (io.BytesIO(sample_wav()), "essai.wav"), "language": "auto",
            })
        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(response.json["transcript"], "Bonjour.\nMerci.")
        self.assertIsNone(response.json["language"])

    def test_rediarization_reuses_source_after_original_job_expires(self):
        with tempfile.TemporaryDirectory() as root:
            with (patch.object(app, "JOB_ROOT", Path(root)),
                  patch.object(app, "_transcribe_words", return_value=[word(0.0, 0.7, "Bonjour.")]) as asr,
                  patch.object(app, "diarize_audio") as diarize):
                def recognize(path, job_id, options):
                    self.assertTrue(path.is_file())
                    self.assertEqual(options, {"max_speakers": 1})
                    turns = [{"start": 0, "end": .7, "speaker": "NOUVELLE_VOIX"}]
                    return {"diarization_turns": turns, "diarization_raw_turns": turns, "diarization_overlaps": []}

                diarize.side_effect = recognize
                response = self.client.post("/transcribe-file", data={
                    "file": (io.BytesIO(sample_wav()), "essai.wav"), "language": "fr",
                    "preprocess": "false",
                })
                source_id = response.json["job_id"]
                app.transcription_queue.join()
                source = self.client.get(f"/status/{source_id}").json
                self.assertTrue(source["rediarize_available"])
                self.assertEqual(self.client.post(f"/rediarize/{source_id}", json={"max_speakers": 0}).status_code, 400)
                with app.gpu_lock:
                    response = self.client.post(f"/rediarize/{source_id}", json={"max_speakers": 1})
                    self.assertEqual(response.status_code, 200)
                    variant_id = response.json["job_id"]
                    app.finished_at[source_id] = 0
                    app._purge_jobs()
                    self.assertEqual(self.client.get(f"/status/{source_id}").status_code, 404)
                app.transcription_queue.join()
                variant = self.client.get(f"/status/{variant_id}").json
                self.assertEqual(variant["status"], "done")
                self.assertEqual(variant["segments"][0]["speaker_id"], "NOUVELLE_VOIX")
                self.assertEqual(variant["diarization_turns"][0]["speaker"], "NOUVELLE_VOIX")
                self.assertEqual(variant["diarization_raw_turns"], variant["diarization_turns"])
                self.assertEqual(variant["diarization_overlaps"], [])
                self.assertEqual(variant["segments"][0]["text"], "Bonjour.")
                self.assertEqual(variant["segments"][0]["end"], source["segments"][0]["end"])
                asr.assert_called_once()
                diarize.assert_called_once()
                with self.client.get(f"/speaker-audio/{variant_id}/NOUVELLE_VOIX") as clip:
                    self.assertEqual(clip.status_code, 200)
                with patch.object(app, "JOB_TTL", 0):
                    app._purge_jobs()

    def test_sentences_on_different_sides_of_turn_are_assigned_separately(self):
        words = [SimpleNamespace(start=0, end=1, word=" Bonjour."),
                 SimpleNamespace(start=1, end=2, word=" Salut.")]
        turns = [{"start": 0, "end": 1, "speaker": "A"}, {"start": 1, "end": 2, "speaker": "B"}]
        segments = app._build_segments(words, turns)
        self.assertEqual([(s["speaker_id"], s["text"]) for s in segments],
                         [("A", "Bonjour."), ("B", "Salut.")])
        self.assertEqual([(s["speaker"], s["text"]) for s in app._build_segments(words)],
                         [(None, "Bonjour."), (None, "Salut.")])

    def test_speaker_attribution_is_smoothed_into_readable_passages(self):
        def word(start, text):
            return SimpleNamespace(start=start, end=start + 0.4, word=" " + text)

        # A parle, un mot bascule a tort vers B, un mot tombe hors des tours, puis B repond.
        first = [word(0, "Je"), word(0.5, "pense"), word(1, "que"), word(1.5, "oui."), word(2, "Et"),
                 word(2.5, "toi"), word(3.5, "alors ?")]
        second = [word(5, "Moi"), word(5.5, "je"), word(6, "suis"), word(6.5, "d'accord.")]
        later = [word(12, "Bien.")]
        turns = [{"start": 0, "end": 1, "speaker": "A"}, {"start": 1, "end": 1.4, "speaker": "B"},
                 {"start": 1.4, "end": 3, "speaker": "A"}, {"start": 5, "end": 7, "speaker": "B"},
                 {"start": 11.8, "end": 12.4, "speaker": "B"}]
        segments = app._build_segments(first + second + later, turns)
        self.assertEqual([(s["speaker_id"], s["text"]) for s in segments], [
            ("A", "Je pense que oui. Et toi alors ?"),
            ("B", "Moi je suis d'accord."),
            ("B", "Bien."),
        ])
        self.assertEqual(app._diarized_transcript(segments),
                         "LOCUTEUR 1 (00:00) : Je pense que oui. Et toi alors ?\n\n"
                         "LOCUTEUR 2 (00:05) : Moi je suis d'accord. Bien.")

    def test_page_loads_the_shared_clerk_script(self):
        with self.client.get("/") as page:
            self.assertIn('<script src="/clerk.js"></script>', page.get_data(as_text=True))
        script = self.client.get("/clerk.js")
        self.assertEqual(script.status_code, 200)
        self.assertIn("function clerkTranscript", script.get_data(as_text=True))
        script.close()

    def test_clerk_transcript_matches_the_shared_reference(self):
        # Meme fichier que tests/test_editor.cjs : le serveur et clerk.js produisent le meme texte.
        # Le premier chevauchement dure moins d'une seconde : il n'est pas signale.
        case = json.loads(Path(__file__).with_name("fixtures").joinpath("clerk_format.json")
                          .read_text(encoding="utf-8"))
        self.assertEqual(app._diarized_transcript(case["segments"], case["overlaps"]), case["expected"])

    def test_voice_changes_inside_a_sentence_only_on_a_capitalized_word(self):
        def sentence(text):
            return [word(i, i + 0.9, token) for i, token in enumerate(text.split())]

        turns = [{"start": 0, "end": 3, "speaker": "A"}, {"start": 3, "end": 7, "speaker": "B"},
                 {"start": 7, "end": 13, "speaker": "A"}]
        # Reponse sans ponctuation : la majuscule marque la nouvelle prise de parole.
        segments = app._build_segments(sentence("tu avais combien J'avais eu vingt."), turns[:2])
        self.assertEqual([(s["speaker_id"], s["text"]) for s in segments],
                         [("A", "tu avais combien"), ("B", "J'avais eu vingt.")])
        # A, puis B sur quatre mots en minuscule, puis A : la phrase reste entiere chez A.
        segments = app._build_segments(sentence("Et puis j'ai telecharge un fichier ou j'ai mis tout ca."), turns)
        self.assertEqual([(s["speaker_id"], s["text"]) for s in segments],
                         [("A", "Et puis j'ai telecharge un fichier ou j'ai mis tout ca.")])

    def test_backchannel_sentences_are_dropped_and_turns_rejoined(self):
        tokens = "J'ai revu ton tableau. Ouais. Hum. Il est clair, oui. D'accord, ok. Bon voilà le reste.".split()
        words = [word(i, i + 0.9, token) for i, token in enumerate(tokens)]
        turns = [{"start": 0, "end": 4, "speaker": "A"}, {"start": 4, "end": 6, "speaker": "B"},
                 {"start": 6, "end": 20, "speaker": "A"}]
        transcript = app._diarized_transcript(app._build_segments(words, turns))
        self.assertEqual(transcript, "LOCUTEUR 1 (00:00) : "
                                     "J'ai revu ton tableau. Il est clair, oui. Bon voilà le reste.")
        # Apres une question, "Ouais." est une reponse et reste au compte rendu.
        answer = [word(0, 0.9, "Tu"), word(1, 1.9, "viens ?"), word(2, 2.9, "Ouais."), word(3, 3.9, "Hum.")]
        self.assertEqual([s["text"] for s in app._build_segments(answer)], ["Tu viens ?", "Ouais."])

    def test_untimed_punctuation_and_words_keep_their_text(self):
        aligned = {"text": "Ça va ? Oui merci !",
                   "chunks": [{"text": "Ça", "timestamp": (0.0, 0.2)}, {"text": "va", "timestamp": (0.2, 0.5)},
                              {"text": "Oui", "timestamp": (1.0, 1.2)}]}
        words = app._timed_words(aligned, 10, 15)
        self.assertEqual([(w.start, w.end, w.word) for w in words],
                         [(10.0, 10.2, " Ça"), (10.2, 10.5, " va ?"), (11.0, 11.2, " Oui merci !")])
        self.assertEqual([s["text"] for s in app._build_segments(words)], ["Ça va ?", "Oui merci !"])
        lost = app._timed_words({"text": "Tout le texte.", "chunks": []}, 10, 15)
        self.assertEqual([(w.start, w.end, w.word) for w in lost], [(10, 15, " Tout le texte.")])

    def test_long_audio_is_cut_at_the_quietest_point(self):
        rate = app.SAMPLE_RATE
        audio = np.full(700 * rate, 0.1, dtype=np.float32)
        audio[297 * rate:298 * rate] = 0
        bounds = app._window_bounds(audio)
        self.assertEqual(len(bounds), 4)
        self.assertTrue(297 * rate <= bounds[1] <= 298 * rate)
        self.assertEqual((bounds[0], bounds[-1]), (0, len(audio)))
        self.assertEqual(app._window_bounds(audio[:rate]), [0, rate])

    def test_transcription_queue_is_bounded_and_preserves_order(self):
        release = threading.Event()
        started = []

        def run(job_id, url, options):
            started.append(url)
            release.wait(5)
            app.jobs[job_id]["status"] = "done"

        with tempfile.TemporaryDirectory() as root:
            with (patch.object(app, "JOB_ROOT", Path(root)),
                  patch.object(app, "jobs", {}), patch.object(app, "finished_at", {}),
                  patch.object(app, "run_transcription", side_effect=run)):
                urls = [f"https://example.org/{index}" for index in range(5)]
                try:
                    responses = [self.client.post("/transcribe", json={"url": url}) for url in urls]
                    self.assertEqual([r.status_code for r in responses], [200, 200, 200, 200, 429])
                    self.assertLessEqual(len(started), 1)
                finally:
                    release.set()
                    app.transcription_queue.join()
                self.assertEqual(started, urls[:4])

    def test_live_busy_and_upload_limit_have_cors(self):
        with app.gpu_lock, tempfile.TemporaryDirectory() as root:
            with patch.object(app, "JOB_ROOT", Path(root)):
                response = self.client.post("/api/transcribe-live", data={
                    "audio": (io.BytesIO(sample_wav()), "essai.wav"),
                })
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers.get("Access-Control-Allow-Origin"), "*")
        with patch.object(app, "LIVE_UPLOAD_LIMIT", 2048):
            response = self.client.post("/api/transcribe-live", data={
                "audio": (io.BytesIO(sample_wav()), "essai.wav"),
            })
        self.assertEqual(response.status_code, 413)
        self.assertTrue(response.is_json)
        self.assertEqual(response.headers.get("Access-Control-Allow-Origin"), "*")


class SubtitleJobTests(unittest.TestCase):
    CUES = [subtitles.Cue(1.0, 2.0, "ON Y VA")]

    def setUp(self):
        self.client = app.app.test_client()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patches = [patch.object(app, "JOB_ROOT", self.root)]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in self.patches:
            item.stop()
        with patch.object(app, "JOB_ROOT", self.root), patch.object(app, "JOB_TTL", 0):
            app._purge_jobs()
        self.tmp.cleanup()

    def video_job(self, status="done", kind="video"):
        """Tache video terminee, comme apres /download-video."""
        job_id = str(uuid.uuid4())
        directory = self.root / job_id
        directory.mkdir()
        video = directory / "video.mp4"
        video.write_bytes(b"video")
        job = app._new_job("Mon titre", kind=kind)
        job["status"] = status
        with app.jobs_lock:
            app.jobs[job_id] = job
            app._video_files[job_id] = video
        return job_id, video

    def read(self, body, cues=CUES, error=None, duration=30.0):
        with patch.object(app.subtitles, "read_subtitles", return_value=cues, side_effect=error) as read, \
                patch.object(app.subtitles, "video_duration", return_value=duration):
            response = self.client.post("/read-subtitles", json=body)
            app.transcription_queue.join()
        return response, read

    def test_subtitle_transcript_joins_chunks_closer_than_1_5_seconds(self):
        cues = [{"start": 0, "end": 1, "text": "Bonjour à tous"}, {"start": 1.2, "end": 2, "text": "on y va"},
                {"start": 5, "end": 6, "text": "fin"}]
        self.assertEqual(app._subtitle_transcript(cues), "00:00 Bonjour à tous on y va\n00:05 fin")
        self.assertTrue(app._subtitle_srt(cues).startswith(
            "1\n00:00:00,000 --> 00:00:01,000\nBonjour à tous\n\n2\n00:00:01,200 --> 00:00:02,000\n"))

    def test_back_to_back_captions_still_break_at_sentences_and_every_10_seconds(self):
        cues = [{"start": 0, "end": 1, "text": "Fin de phrase."}, {"start": 1.1, "end": 2, "text": "Nouvelle"}]
        cues += [{"start": 2 + i, "end": 3 + i, "text": f"mot{i}"} for i in range(12)]
        self.assertEqual(app._subtitle_transcript(cues).splitlines(), [
            "00:00 Fin de phrase.",
            "00:01 Nouvelle mot0 mot1 mot2 mot3 mot4 mot5 mot6 mot7 mot8 mot9",
            "00:12 mot10 mot11"])

    def test_reading_a_downloaded_video_copies_it_and_survives_a_restart(self):
        video_id, video = self.video_job()
        response, read = self.read({"video_job_id": video_id, "zone": "bas"})
        job_id = response.json["job_id"]
        status = self.client.get(f"/status/{job_id}").json
        self.assertEqual((status["kind"], status["status"], status["title"]), ("subtitles", "done", "Mon titre"))
        self.assertEqual(status["subtitles"], [{"start": 1.0, "end": 2.0, "text": "ON Y VA"}])
        self.assertEqual(status["transcript"], "00:01 ON Y VA")
        self.assertEqual(status["model_used"], subtitles.OCR_LABEL)
        self.assertEqual(read.call_args.args[1], "bas")
        self.assertNotEqual(read.call_args.args[0], video)
        self.assertEqual(sorted(path.name for path in (self.root / job_id).iterdir()), [app.RESULT_FILE])
        self.assertTrue(video.is_file())
        with self.client.get(f"/subtitles/{job_id}.srt") as srt:
            self.assertEqual(srt.status_code, 200)
            self.assertIn("ON Y VA", srt.get_data(as_text=True))
            self.assertIn("Mon titre.srt", srt.headers["Content-Disposition"])
        for store in (app.jobs, app.finished_at):
            store.pop(job_id, None)
        self.assertEqual(app._restore_results(), 1)
        self.assertEqual(self.client.get(f"/status/{job_id}").json["subtitles"], status["subtitles"])
        with self.client.get(f"/subtitles/{job_id}.json") as data:
            self.assertEqual(data.json, status["subtitles"])

    def test_extract_bounds_reach_the_reading(self):
        video_id, _ = self.video_job()
        response, read = self.read({"video_job_id": video_id, "clip_start": 5, "clip_end": 20})
        self.assertEqual(read.call_args.args[1:], ("ecran", 5, 20))
        self.assertEqual(self.client.get(f"/status/{response.json['job_id']}").json["duration_secs"], 15)

    def test_the_applied_zone_and_the_whole_frame_record_reach_the_status(self):
        video_id, _ = self.video_job()

        def read(*args, on_zone=None, **kwargs):
            on_zone("bas", [subtitles.Cue(1.0, 2.0, "ON Y VA"), subtitles.Cue(3.0, 4.0, "DECOR")])
            return self.CUES
        with patch.object(app.subtitles, "read_subtitles", side_effect=read), \
                patch.object(app.subtitles, "video_duration", return_value=30.0):
            response = self.client.post("/read-subtitles", json={"video_job_id": video_id})
            app.transcription_queue.join()
        status = self.client.get(f"/status/{response.json['job_id']}").json
        self.assertEqual(status["zone_applied"], "bas")
        self.assertEqual([cue["text"] for cue in status["full_subtitles"]], ["ON Y VA", "DECOR"])
        self.assertEqual(status["full_transcript"], "00:01 ON Y VA DECOR")
        self.assertNotIn("full_subtitles", self.client.get(f"/status/{response.json['job_id']}?summary=1").json)

    def test_an_extract_starting_after_the_end_fails_instead_of_an_empty_record(self):
        video_id, _ = self.video_job()
        response, read = self.read({"video_job_id": video_id, "clip_start": 40})
        status = self.client.get(f"/status/{response.json['job_id']}").json
        self.assertEqual((status["status"], status["error"]),
                         ("error", "Aucune image dans cet extrait : la vidéo dure 30 s."))
        read.assert_not_called()

    def test_an_internal_value_error_is_not_shown_to_the_user(self):
        video_id, _ = self.video_job()
        with self.assertLogs(app.app.logger, "ERROR"):
            response, _ = self.read({"video_job_id": video_id}, error=ValueError("could not convert 'N/A'"))
        status = self.client.get(f"/status/{response.json['job_id']}").json
        self.assertEqual(status["error"], "Le traitement a échoué. Consultez le journal du serveur.")

    def test_a_link_without_video_says_so(self):
        job_id = str(uuid.uuid4())
        with app.jobs_lock:
            app.jobs[job_id] = app._new_job(kind="subtitles")
        with patch.object(app, "YTDLP_BIN", [sys.executable, "-c", "raise SystemExit(1)"]):
            app.run_subtitles_from_url(job_id, "https://a.b/audio", {"zone": "ecran", "clip_start": 0, "clip_end": None})
        self.assertEqual(app.jobs[job_id]["error"],
                         "Aucune vidéo lisible à ce lien : audio seul, image ou lien non pris en charge.")

    def test_video_without_text_finishes_with_an_empty_record(self):
        video_id, _ = self.video_job()
        response, _ = self.read({"video_job_id": video_id}, cues=[])
        status = self.client.get(f"/status/{response.json['job_id']}").json
        self.assertEqual((status["status"], status["subtitles"], status["transcript"]), ("done", [], ""))
        self.assertIn("Aucun sous-titre lu.", [entry["msg"] for entry in status["logs"]])

    def test_file_without_video_fails_with_a_clear_message(self):
        video_id, _ = self.video_job()
        response, _ = self.read({"video_job_id": video_id}, error=subtitles.SubtitleError("Aucune image vidéo dans ce fichier."))
        status = self.client.get(f"/status/{response.json['job_id']}").json
        self.assertEqual((status["status"], status["error"]), ("error", "Aucune image vidéo dans ce fichier."))

    def test_read_subtitles_rejects_bad_requests(self):
        video_id, _ = self.video_job()
        transcription_id, _ = self.video_job(kind="transcription")
        running_id, _ = self.video_job(status="downloading")
        cases = [({}, 400), ({"url": "https://a.b/v", "video_job_id": video_id}, 400),
                 ({"video_job_id": video_id, "zone": "coin"}, 400), ({"video_job_id": "pas-un-id"}, 400),
                 ({"video_job_id": 12}, 400), ({"video_job_id": transcription_id}, 409),
                 ({"video_job_id": running_id}, 409), ({"video_job_id": str(uuid.uuid4())}, 404),
                 ({"video_job_id": video_id, "clip_start": 5, "clip_end": 2}, 400),
                 ({"url": "file:///c:/secret.mp4"}, 400)]
        for body, code in cases:
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/read-subtitles", json=body).status_code, code)

    def download(self, quality):
        """Lance /download-video sans reseau : rend le statut final et les options passees a yt-dlp."""
        def fetch(job_id, url, format_args, *failure):
            path = self.root / job_id / ("video.m4a" if quality == "audio" else "video.mp4")
            path.write_bytes(b"media")
            return path

        with patch.object(app, "_fetch_video", side_effect=fetch) as fetched:
            response = self.client.post("/download-video", json={"url": "https://a.b/v", "quality": quality})
            job_id = response.json["job_id"]
            for _ in range(200):
                status = self.client.get(f"/status/{job_id}").json
                if status["status"] in ("done", "error"):
                    break
                time.sleep(0.01)
        return job_id, status, fetched.call_args.args[2]

    def test_sound_only_download_keeps_no_image(self):
        job_id, status, args = self.download("audio")
        self.assertEqual((status["status"], status["audio_only"], status["video_ext"]), ("done", True, "m4a"))
        self.assertIn("-x", args)
        self.assertTrue(args[args.index("-f") + 1].startswith("ba"))
        response = self.client.post("/read-subtitles", json={"video_job_id": job_id})
        self.assertEqual(response.status_code, 409)
        self.assertIn("que le son", response.json["error"])

    def failed_job(self, route, output):
        """Tache lancee avec un faux yt-dlp qui ecrit output puis echoue."""
        script = f"import sys; sys.stderr.buffer.write({output.encode()!r}); sys.exit(1)"
        with patch.object(app, "YTDLP_BIN", [sys.executable, "-c", script]):
            job_id = self.client.post(route, json={"url": "https://a.b/v"}).json["job_id"]
            for _ in range(500):
                status = self.client.get(f"/status/{job_id}").json
                if status["status"] in ("done", "error"):
                    return status
                time.sleep(0.01)

    def test_a_site_block_is_told_apart_from_a_bad_link(self):
        blocks = ("ERROR: [youtube] x: Sign in to confirm you\u2019re not a bot. Use --cookies",
                  "ERROR: [youtube] x: Unable to download webpage: HTTP Error 429: Too Many Requests")
        for route in ("/download-video", "/transcribe", "/read-subtitles"):
            for output in blocks:
                with self.subTest(route=route, output=output):
                    self.assertEqual(self.failed_job(route, output)["error"], app.SITE_BLOCKED)
            with self.subTest(route=route, output="autre"):
                error = self.failed_job(route, "ERROR: [youtube] x: Video unavailable")["error"]
                self.assertNotEqual(error, app.SITE_BLOCKED)

    def test_light_video_is_picked_by_the_short_side(self):
        # Un filtre height<=240 ne trouverait rien sur une video verticale.
        _, status, args = self.download("240")
        self.assertFalse(status["audio_only"])
        self.assertNotIn("height", " ".join(args))
        self.assertTrue(args[args.index("-S") + 1].startswith("res:240,"))

    def test_a_downloaded_file_is_transcribed_without_a_new_download(self):
        video_id, video = self.video_job()
        with patch.object(app, "_transcribe_source") as run:
            response = self.client.post("/transcribe", json={"video_job_id": video_id, "language": "fr"})
            app.transcription_queue.join()
        self.assertEqual(response.status_code, 200)
        source = run.call_args.args[1]
        self.assertEqual(source.parent.name, response.json["job_id"])
        self.assertEqual(run.call_args.kwargs["language"], "fr")
        status = self.client.get(f"/status/{response.json['job_id']}").json
        self.assertEqual((status["kind"], status["title"]), ("transcription", "Mon titre"))
        self.assertTrue(video.is_file())

    def test_transcribe_rejects_bad_download_ids(self):
        video_id, _ = self.video_job()
        running_id, _ = self.video_job(status="downloading")
        for body, code in (({}, 400), ({"video_job_id": "pas-un-id"}, 400), ({"video_job_id": running_id}, 409),
                           ({"url": "https://a.b/v", "video_job_id": video_id}, 400),
                           ({"video_job_id": str(uuid.uuid4())}, 404)):
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/transcribe", json=body).status_code, code)

    def test_reading_from_a_link_starts_a_download_job(self):
        with patch.object(app, "_start_job", return_value=("", 200)) as start:
            self.client.post("/read-subtitles", json={"url": "https://www.youtube.com/shorts/x", "zone": "milieu"})
        target, args = start.call_args.args
        self.assertIs(target, app.run_subtitles_from_url)
        self.assertEqual(args[0], "https://www.youtube.com/shorts/x")
        self.assertEqual(args[1]["zone"], "milieu")
        self.assertIs(start.call_args.kwargs["slots"], app.transcription_slots)
        self.assertEqual(start.call_args.kwargs["job"]["kind"], "subtitles")

    def test_vertical_videos_are_fetched_at_720_by_the_short_side(self):
        args = app.SUBTITLE_VIDEO_FORMAT
        self.assertIn("res:720", args[args.index("-S") + 1])

    def test_summary_status_omits_the_subtitles(self):
        video_id, _ = self.video_job()
        response, _ = self.read({"video_job_id": video_id})
        self.assertNotIn("subtitles", self.client.get(f"/status/{response.json['job_id']}?summary=1").json)

    def test_subtitle_files_need_a_finished_subtitle_job(self):
        video_id, _ = self.video_job()
        self.assertEqual(self.client.get(f"/subtitles/{video_id}.srt").status_code, 404)
        self.assertEqual(self.client.get(f"/subtitles/{uuid.uuid4()}.txt").status_code, 404)
        response, _ = self.read({"video_job_id": video_id})
        self.assertEqual(self.client.get(f"/subtitles/{response.json['job_id']}.exe").status_code, 404)


if __name__ == "__main__":
    unittest.main()
