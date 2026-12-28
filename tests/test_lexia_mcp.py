import json
import os
import sys
import tempfile
import threading
import unittest
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent" / "plugin"))
import lexia_mcp  # noqa: E402


class FakeLexia:
    """Faux LEX-IA : chaque tache se termine apres `finish_after_polls` interrogations."""

    def __init__(self):
        self.jobs, self.bodies, self.uploads = {}, {}, {}
        self.finish_after_polls = 0
        self.status_calls = 0
        self.error = None
        self.empty = False
        self.zone_applied = None
        self.audio_only = False
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, code, payload=None, raw=None):
                body = raw if raw is not None else json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                data = self.rfile.read(int(self.headers["Content-Length"]))
                if fake.error:
                    return self.reply(400, {"error": fake.error})
                if self.path == "/transcribe-file":
                    fake.uploads[self.path] = data
                else:
                    fake.bodies[self.path] = json.loads(data)
                kind = {"/download-video": "video", "/read-subtitles": "subtitles"}.get(self.path, "transcription")
                job_id = str(uuid.uuid4())
                fake.jobs[job_id] = {"kind": kind, "polls": 0}
                self.reply(200, {"job_id": job_id})

            def do_GET(self):
                path, _, query = self.path.partition("?")
                job_id = path.rsplit("/", 1)[-1]
                job = fake.jobs.get(job_id)
                if path.startswith("/download-video-file/") and job:
                    return self.reply(200, raw=b"VIDEO")
                if not path.startswith("/status/"):
                    return self.reply(404, {"error": "?"})
                fake.status_calls += 1
                if job is None:
                    return self.reply(404, {"error": "Job introuvable ou expiré"})
                job["polls"] += 1
                done = job["polls"] > fake.finish_after_polls
                status = {"kind": job["kind"], "status": "done" if done else "reading", "title": "Mon titre"}
                if done and query != "summary=1":
                    status.update(transcript="00:00 Bonjour à tous", video_ext="m4a" if fake.audio_only else "mp4",
                                  audio_only=fake.audio_only,
                                  subtitles=[{"start": 0.0, "end": 1.0, "text": "Bonjour à tous"}],
                                  segments=[{"start": 0.0, "end": 1.0, "text": "Bonjour à tous", "speaker": "Anne"}])
                if done and fake.zone_applied:
                    status.update(zone_applied=fake.zone_applied,
                                  full_subtitles=[{"start": 0.0, "end": 1.0, "text": "Bonjour à tous"},
                                                  {"start": 2.0, "end": 3.0, "text": "DECOR"}],
                                  full_transcript="00:00 Bonjour à tous\n00:02 DECOR")
                if done and fake.empty:
                    status.update(transcript="", subtitles=[])
                self.reply(200, status)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


class LexiaToolTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeLexia()
        self.tmp = tempfile.TemporaryDirectory()
        self.output = Path(self.tmp.name) / "sorties"
        self.patches = [patch.dict(os.environ, {"LEXIA_URL": self.fake.url, "LEXIA_OUTPUT_DIR": str(self.output)}),
                        patch.object(lexia_mcp, "POLL_SECS", 0.01), patch.object(lexia_mcp, "WAIT_SECS", 5)]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in self.patches:
            item.stop()
        self.fake.stop()
        self.tmp.cleanup()

    def test_reading_subtitles_waits_and_writes_the_three_files(self):
        result = lexia_mcp.lire_sous_titres("https://www.youtube.com/shorts/x")
        self.assertEqual(result["etat"], "done")
        self.assertEqual(sorted(Path(f).suffix for f in result["fichiers"]), [".json", ".srt", ".txt"])
        self.assertEqual(result["texte"], "00:00 Bonjour à tous")
        self.assertEqual(result["titre"], "Mon titre")
        self.assertTrue(Path(result["dossier"]).name.endswith("_Mon_titre"))
        self.assertEqual(Path(result["dossier"]).parent, self.output)
        srt = next(Path(f) for f in result["fichiers"] if f.endswith(".srt")).read_text(encoding="utf-8")
        self.assertTrue(srt.startswith("1\n00:00:00,000 --> 00:00:01,000\nBonjour à tous\n"))

    def test_an_applied_zone_is_told_and_the_whole_frame_record_kept(self):
        self.assertNotIn("zone_appliquee", lexia_mcp.lire_sous_titres("https://a.b/v"))
        self.fake.zone_applied = "bas"
        result = lexia_mcp.lire_sous_titres("https://a.b/v")
        self.assertEqual(result["zone_appliquee"], "bas")
        whole = next(Path(f) for f in result["fichiers"] if f.endswith("releve-image-entiere.txt"))
        self.assertIn(whole.name, result["note"])
        self.assertEqual(whole.read_text(encoding="utf-8"), "00:00 Bonjour à tous\n00:02 DECOR")

    def test_a_video_without_captions_is_said_plainly(self):
        self.fake.empty = True
        self.assertEqual(lexia_mcp.lire_sous_titres("https://a.b/v")["texte"], "Aucun sous-titre lu dans cette vidéo.")

    def test_a_video_task_id_is_sent_as_video_job_id(self):
        video_id = str(uuid.uuid4())
        lexia_mcp.lire_sous_titres(video_id, zone="bas", debut=2, fin=8)
        self.assertEqual(self.fake.bodies["/read-subtitles"],
                         {"video_job_id": video_id, "zone": "bas", "clip_start": 2, "clip_end": 8})

    def test_a_long_task_returns_its_id_then_suivre_finishes_it(self):
        self.fake.finish_after_polls = 10_000
        with patch.object(lexia_mcp, "WAIT_SECS", 0.05):
            first = lexia_mcp.transcrire("https://a.b/v")
        self.assertEqual(first["etat"], "reading")
        self.assertIn("suivre", first["message"])
        self.fake.finish_after_polls = 0
        self.fake.jobs[first["tache"]]["polls"] = 0
        result = lexia_mcp.suivre(first["tache"])
        self.assertEqual(result["etat"], "done")
        srt = next(Path(f) for f in result["fichiers"] if f.endswith(".srt")).read_text(encoding="utf-8")
        self.assertIn("Anne : Bonjour à tous", srt)

    def test_a_downloaded_video_is_sent_under_its_title_and_not_as_video(self):
        folder = self.output / "2026-12-26_1730_Colis_livré_chez_le_voisin_ab12cd34"
        folder.mkdir(parents=True)
        (folder / lexia_mcp.TASK_MARK).write_text(str(uuid.uuid4()), encoding="utf-8")
        (folder / "video.mp4").write_bytes(b"VIDEO")
        lexia_mcp.transcrire(str(folder / "video.mp4"))
        self.assertIn('filename="Colis_livré_chez_le_voisin_ab12cd34.mp4"'.encode(), self.fake.uploads["/transcribe-file"])

    def test_following_a_finished_task_again_reuses_its_folder(self):
        first = lexia_mcp.lire_sous_titres("https://a.b/v")
        again = lexia_mcp.suivre(first["tache"])
        third = lexia_mcp.suivre(first["tache"])
        self.assertEqual({first["dossier"], again["dossier"], third["dossier"]}, {first["dossier"]})
        self.assertEqual(len(list(self.output.iterdir())), 1)

    def test_a_local_file_is_uploaded_and_a_missing_one_refused(self):
        local = Path(self.tmp.name) / "réunion.wav"
        local.write_bytes(b"RIFF")
        lexia_mcp.transcrire(str(local), langue="fr", voix=True)
        upload = self.fake.uploads["/transcribe-file"]
        self.assertIn('filename="réunion.wav"'.encode(), upload)
        self.assertIn(b'name="diarize"\r\n\r\ntrue', upload)
        with self.assertRaisesRegex(lexia_mcp.LexiaError, "introuvable.*Donnez un lien ou le chemin"):
            lexia_mcp.transcrire(str(local) + ".absent")

    def test_downloading_a_video_saves_it_in_the_output_folder(self):
        result = lexia_mcp.telecharger_video("https://a.b/v")
        self.assertEqual(self.fake.bodies["/download-video"], {"url": "https://a.b/v", "quality": "720"})
        self.assertEqual(Path(result["video"]).read_bytes(), b"VIDEO")
        self.assertEqual(Path(result["video"]).name, "video.mp4")
        self.assertIn(f"transcrire avec {result['tache']}", result["suite"])

    def test_sound_only_download_gives_an_audio_file(self):
        self.fake.audio_only = True
        result = lexia_mcp.telecharger_video("https://a.b/v", qualite="audio")
        self.assertEqual(self.fake.bodies["/download-video"]["quality"], "audio")
        self.assertEqual(Path(result["audio"]).name, "audio.m4a")
        self.assertEqual(result["fichiers"], [result["audio"]])
        self.assertNotIn("video", result)

    def test_a_download_task_is_transcribed_without_an_upload(self):
        task = lexia_mcp.telecharger_video("https://a.b/v")["tache"]
        lexia_mcp.transcrire(task, langue="fr")
        self.assertEqual(self.fake.bodies["/transcribe"], {"video_job_id": task, "language": "fr", "diarize": False})
        self.assertEqual(self.fake.uploads, {})

    def test_unreachable_lexia_gives_one_clear_error(self):
        with patch.dict(os.environ, {"LEXIA_URL": "http://127.0.0.1:9"}):
            with self.assertRaisesRegex(lexia_mcp.LexiaError,
                                        "LEX-IA ne répond pas sur http://127.0.0.1:9 : lancez tray.bat"):
                lexia_mcp.suivre(str(uuid.uuid4()))

    def test_expired_task_is_reported_without_retrying(self):
        with self.assertRaisesRegex(lexia_mcp.LexiaError,
                                    "Tâche introuvable ou expirée sur LEX-IA .*relancez l'outil qui l'a créée"):
            lexia_mcp.suivre(str(uuid.uuid4()))
        self.assertEqual(self.fake.status_calls, 1)

    def test_server_errors_are_returned_as_sent(self):
        self.fake.error = "Zone non supportée : ecran, haut, milieu ou bas."
        with self.assertRaisesRegex(lexia_mcp.LexiaError, "^Zone non supportée : ecran, haut, milieu ou bas.$"):
            lexia_mcp.lire_sous_titres("https://a.b/v")

    def test_a_source_that_is_neither_a_link_nor_a_task_is_refused(self):
        with self.assertRaisesRegex(lexia_mcp.LexiaError, "lien ou l'identifiant"):
            lexia_mcp.lire_sous_titres("C:/videos/film.mp4")

    def test_titles_are_cleaned_into_one_folder_inside_the_output_dir(self):
        folder = lexia_mcp._output_folder("../..\\Réunion: 🎉 *test*", "subtitles", str(uuid.uuid4()))
        self.assertEqual(folder.parent, self.output)
        self.assertNotRegex(folder.name, r"[\\/:*🎉]")
        self.assertIn("Réunion", folder.name)
        again = lexia_mcp._output_folder("../..\\Réunion: 🎉 *test*", "subtitles", "abcdef12-0000")
        self.assertNotEqual(again, folder)


class CompareTests(unittest.TestCase):
    setUp, tearDown = LexiaToolTests.setUp, LexiaToolTests.tearDown

    def job(self, kind, polls=5):
        job_id = str(uuid.uuid4())
        self.fake.jobs[job_id] = {"kind": kind, "polls": polls}
        return job_id

    def test_screen_and_voice_are_aligned_and_saved_with_the_captions(self):
        result = lexia_mcp.comparer(self.job("subtitles"), self.job("transcription"))
        self.assertEqual(result["texte"], "00:00 voix (Anne) : Bonjour à tous\n      écran : Bonjour à tous")
        self.assertEqual([Path(f).name for f in result["fichiers"]], ["comparaison.txt"])
        self.assertEqual(Path(result["fichiers"][0]).read_text(encoding="utf-8"), result["texte"])

    def test_text_shown_without_speech_is_kept_on_its_own_line(self):
        lines = lexia_mcp._compare([{"start": 0.0, "end": 1.0, "text": "Bonjour"}, {"start": 5.0, "end": 6.0, "text": "FIN"}],
                                   [{"start": 0.0, "end": 1.2, "text": "Bonjour", "speaker": None}])
        self.assertEqual(lines, "00:00 voix : Bonjour\n      écran : Bonjour\n00:05 écran seul : FIN")

    def test_a_caption_goes_with_the_sentence_it_overlaps_most(self):
        lines = lexia_mcp._compare([{"start": 1.8, "end": 3.0, "text": "deux"}],
                                   [{"start": 0.0, "end": 2.0, "text": "un"}, {"start": 2.0, "end": 3.0, "text": "deux"}])
        self.assertEqual(lines, "00:00 voix : un\n      écran : -\n00:02 voix : deux\n      écran : deux")

    def test_the_two_tasks_must_be_of_the_right_kinds(self):
        with self.assertRaisesRegex(lexia_mcp.LexiaError, "transcription"):
            lexia_mcp.comparer(self.job("subtitles"), self.job("subtitles"))

    def test_an_unfinished_task_asks_for_suivre(self):
        self.fake.finish_after_polls = 10_000
        with self.assertRaisesRegex(lexia_mcp.LexiaError, "suivre"):
            lexia_mcp.comparer(self.job("subtitles", 0), self.job("transcription", 0))


class ToolWrapperTests(unittest.TestCase):
    def test_a_lexia_error_reaches_the_agent_with_its_message(self):
        class ToolError(Exception):
            pass

        def outil(tache: str) -> dict:
            """Documentation de l'outil."""
            raise lexia_mcp.LexiaError("Tâche introuvable ou expirée sur LEX-IA.")

        wrapped = lexia_mcp._as_tool(outil, ToolError)
        self.assertEqual((wrapped.__name__, wrapped.__doc__), ("outil", "Documentation de l'outil."))
        with self.assertRaisesRegex(ToolError, "^Tâche introuvable ou expirée sur LEX-IA.$"):
            wrapped("x")


if __name__ == "__main__":
    unittest.main()
