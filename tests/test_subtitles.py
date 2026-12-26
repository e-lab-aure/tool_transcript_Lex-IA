import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import subtitles


# La police integree a Pillow n'a pas les lettres accentuees.
BOLD_FONT = "C:/Windows/Fonts/arialbd.ttf"


def cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def piece(cx, cy, text, confidence=0.9, size=20):
    """Morceau lu centre en (cx, cy), en pixels, comme le rend le moteur."""
    half = size / 2
    return ([[cx - 40, cy - half], [cx + 40, cy - half], [cx + 40, cy + half], [cx - 40, cy + half]],
            text, confidence)


def make_video(path: Path, size: str = "360x640", seconds: int = 3) -> Path:
    """Fond noir avec un rectangle blanc dans le tiers du bas, visible de 1 s a 2 s."""
    width, height = (int(v) for v in size.split("x"))
    box = (f"drawbox=x=20:y={height * 3 // 4}:w={width - 40}:h={height // 10}"
           ":color=white:t=fill:enable='gte(t,1)*lt(t,2)'")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=black:s={size}:r=30:d={seconds}",
         "-vf", box, "-pix_fmt", "yuv444p", "-c:v", "libx264", str(path)],
        check=True, capture_output=True)
    return path


# Vingt sous-titres assez differents pour ne pas passer pour des lectures voisines.
WORDS = ["bonjour", "maison", "voiture", "jardin", "fenetre", "soleil", "riviere", "montagne", "chapeau", "bateau",
         "orange", "tableau", "crayon", "ordinateur", "musique", "lumiere", "cuisine", "plage", "foret", "village"]


class SamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.video = make_video(root / "vertical.mp4")
        cls.odd_video = make_video(root / "odd.mp4", "361x641")
        cls.wide_video = make_video(root / "wide.mp4", "1920x1080", 1)
        cls.wav = root / "audio.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=1", str(cls.wav)],
                       check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_vertical_video_yields_ten_frames_per_second_of_the_zone(self):
        frames = list(subtitles.sample_frames(self.video, "bas"))
        self.assertEqual(len(frames), 30)
        self.assertAlmostEqual(frames[10][0], 1.0, places=2)
        self.assertEqual(frames[0][1].dtype, np.uint8)
        self.assertEqual(frames[0][1].shape, (320, 360))  # moitie basse

    def test_odd_sized_video_is_cropped_without_error(self):
        shape = next(subtitles.sample_frames(self.odd_video, "milieu"))[1].shape
        self.assertEqual(shape[1] % 2, 0)

    def test_wide_video_is_scaled_down_to_720_pixels(self):
        self.assertEqual(next(subtitles.sample_frames(self.wide_video, "ecran"))[1].shape[1], 720)

    def test_extract_bounds_limit_the_frames(self):
        times = [t for t, _ in subtitles.sample_frames(self.video, "ecran", start=1, end=2)]
        self.assertAlmostEqual(times[0], 1.0, places=2)
        self.assertLess(times[-1], 2.0)

    def test_change_is_seen_when_the_box_appears_and_disappears_only(self):
        flags, previous = [], None
        for _, frame in subtitles.sample_frames(self.video, "bas"):
            flags.append(subtitles.changed(previous, frame))
            previous = frame
        self.assertEqual([i for i, flag in enumerate(flags) if flag], [0, 10, 20])

    def test_audio_only_file_is_rejected_with_a_clear_message(self):
        with self.assertRaisesRegex(subtitles.SubtitleError, "Aucune image vidéo"):
            subtitles.video_duration(self.wav)

    def test_a_reading_cut_short_is_an_error_and_not_a_partial_record(self):
        real_popen = subprocess.Popen
        frame = 360 * 320
        script = f"import sys; sys.stdout.buffer.write(bytes({frame})); sys.stderr.write('boom'); sys.exit(1)"

        def dying_ffmpeg(cmd, **kwargs):
            if cmd[0] == subtitles.FFMPEG_BIN:
                cmd = [sys.executable, "-c", script]
            return real_popen(cmd, **kwargs)

        with patch.object(subtitles.subprocess, "Popen", dying_ffmpeg), \
                self.assertLogs("subtitles", "WARNING") as logs, \
                self.assertRaisesRegex(subtitles.SubtitleError, "interrompue"):
            list(subtitles.sample_frames(self.video, "bas"))
        self.assertIn("boom", logs.output[0])


def merge(runs):
    """Deroule [(texte, nombre d'images)] en lectures espacees de 0,1 s, puis les fusionne."""
    readings, index = [], 0
    for text, count in runs:
        for _ in range(count):
            readings.append(subtitles.Reading(index / 10, text, 0.9))
            index += 1
    return subtitles.merge_readings(readings)


class MergeTests(unittest.TestCase):
    def assertCues(self, cues, expected):
        self.assertEqual([c.text for c in cues], [e[2] for e in expected])
        for cue, (start, end, _) in zip(cues, expected):
            self.assertAlmostEqual(cue.start, start, delta=1e-6)
            self.assertAlmostEqual(cue.end, end, delta=1e-6)

    def test_flicker_is_absorbed_and_the_most_frequent_reading_kept(self):
        cues = merge([("Salut tout le monde", 6), ("Salut tout le rnonde", 1), ("Salut tout le monde", 3)])
        self.assertCues(cues, [(0.0, 1.0, "Salut tout le monde")])

    def test_word_by_word_reveal_keeps_the_full_line_and_its_start(self):
        cues = merge([("Bonjour", 3), ("Bonjour à", 3), ("Bonjour à tous", 4)])
        self.assertCues(cues, [(0.0, 1.0, "Bonjour à tous")])

    def test_a_shorter_misreading_of_a_growing_line_does_not_truncate_it(self):
        cues = merge([("Bonjour à tous", 4), ("Bonjour à", 1), ("Bonjour à tous", 3)])
        self.assertCues(cues, [(0.0, 0.8, "Bonjour à tous")])

    def test_a_short_real_chunk_is_kept(self):
        cues = merge([("", 2), ("ON Y VA", 4), ("", 2)])
        self.assertCues(cues, [(0.2, 0.6, "ON Y VA")])

    def test_a_reading_seen_on_one_frame_only_is_noise(self):
        self.assertEqual(merge([("", 3), ("%%", 1), ("", 3), ("x", 1), ("", 2)]), [])

    def test_a_different_text_opens_a_new_cue(self):
        cues = merge([("Bonjour à tous", 5), ("comment ça va", 5)])
        self.assertEqual([c.text for c in cues], ["Bonjour à tous", "comment ça va"])
        self.assertAlmostEqual(cues[1].start, 0.5)


class JoinLinesTests(unittest.TestCase):
    def test_pieces_are_read_top_to_bottom_then_left_to_right(self):
        def box(x, y):
            return [[x, y], [x + 50, y], [x + 50, y + 20], [x, y + 20]]
        pieces = [(box(100, 52), "tous", 0.8), (box(0, 50), "Bonjour", 0.9), (box(0, 100), "on y va", 0.7)]
        text, confidence = subtitles.join_lines(pieces)
        self.assertEqual(text, "Bonjour tous on y va")
        self.assertAlmostEqual(confidence, 0.8)

    def test_spaces_inside_a_piece_are_collapsed(self):
        box = [[0, 0], [50, 0], [50, 20], [0, 20]]
        self.assertEqual(subtitles.join_lines([(box, " Bonjour  à   tous ", 0.9)])[0], "Bonjour à tous")

    def test_nothing_read_gives_an_empty_text(self):
        self.assertEqual(subtitles.join_lines([]), ("", 0.0))


class StaticTextTests(unittest.TestCase):
    SHAPE = (200, 100)  # hauteur, largeur

    def frames(self, shirt_frames, caption_frames, total=100):
        return [[piece(50, 40, "PARIS" if i % 2 else "PARI")] * (i in shirt_frames)
                + [piece(50, 120, "Bonjour")] * (i in caption_frames) for i in range(total)]

    def test_text_back_in_place_all_along_is_dropped_with_its_variants(self):
        shirt = {i for i in range(100) if i % 10 < 5}            # 10 apparitions sur toute la video
        caption = set(range(10, 30)) | set(range(80, 90))        # un sous-titre qui revient une fois
        frames = self.frames(shirt, caption)
        static = subtitles.static_text(frames, self.SHAPE)
        kept = [subtitles.drop_static(pieces, static, self.SHAPE) for pieces in frames]
        self.assertEqual({p[1] for pieces in kept for p in pieces}, {"Bonjour"})

    def test_text_in_place_for_less_than_half_the_video_is_kept(self):
        shirt = {i for i in range(40) if i % 8 < 4}              # 5 apparitions, sur 40 % de la video
        frames = self.frames(shirt, set())
        self.assertEqual(subtitles.static_text(frames, self.SHAPE), set())

    def test_a_caption_shown_once_for_most_of_the_video_is_kept(self):
        frames = self.frames(set(), set(range(0, 90)))
        self.assertEqual(subtitles.static_text(frames, self.SHAPE), set())


class CaptionRowsTests(unittest.TestCase):
    SHAPE = (200, 100)  # hauteur, largeur : une bande de 5 % fait 10 pixels

    def kept(self, frames):
        return [p[1] for pieces in subtitles.keep_captions(frames, self.SHAPE) for p in pieces]

    def test_a_filmed_document_outside_the_caption_row_is_dropped(self):
        document = [piece(50, 40, "Fait à : Paris"), piece(50, 60, "Signature"), piece(50, 80, "M. MARC")]
        frames = [[piece(50, 160, f"mot{i // 5}")] + document * (20 <= i < 60) for i in range(100)]
        self.assertEqual(set(self.kept(frames)), {f"mot{i}" for i in range(20)})

    def test_captions_shown_in_two_places_are_both_kept(self):
        frames = [[piece(50, 40, f"haut{i // 10}"), piece(50, 140, f"bas{i // 25}")]
                  + [piece(50, 100, "decor")] * (i > 50) for i in range(100)]
        self.assertEqual({text[:3] for text in self.kept(frames)}, {"hau", "bas"})

    def test_a_flickering_decor_does_not_hide_the_caption_row(self):
        shirt = ["AIS", "RIS", "CAIS", "LAIS"]  # un tee-shirt lu differemment d'une image a l'autre
        frames = [[piece(50, 40, shirt[i % 4]), piece(50, 160, f"mot{i // 10}")] for i in range(100)]
        self.assertEqual(set(self.kept(frames)), {f"mot{i}" for i in range(10)})

    def test_a_clock_changing_every_frame_does_not_hide_the_captions(self):
        frames = [[piece(50, 20, f"00:{i // 10:02d}.{i % 10}"), piece(50, 160, f"mot{i // 20}")] for i in range(200)]
        self.assertTrue({f"mot{i}" for i in range(10)} <= set(self.kept(frames)))

    def test_a_line_jittering_across_two_rows_does_not_win(self):
        frames = [[piece(50, 155 + (1 if i % 2 else -1), "Signature du client"), piece(50, 60, f"mot{i // 20}")]
                  for i in range(200)]
        self.assertEqual(set(self.kept(frames)), {f"mot{i}" for i in range(10)})

    def test_a_second_speaker_with_fewer_captions_is_kept(self):
        frames = [[piece(50, 30, f"haut{i // 10}"), piece(50, 170, f"bas{i // 40}")] for i in range(200)]
        self.assertEqual({text[:3] for text in self.kept(frames)}, {"hau", "bas"})

    def test_a_short_clip_is_not_filtered(self):
        frames = [[piece(50, 160, "un seul long sous-titre")] + [piece(50, 60, "BOULANGERIE")] * (i % 10 != 9)
                  for i in range(50)]
        self.assertEqual(set(self.kept(frames)), {"un seul long sous-titre", "BOULANGERIE"})

    def test_text_kept_outside_the_main_caption_zone_gives_a_zone_hint(self):
        frames = [[piece(50, 160, f"mot{i // 5}"), piece(50, 40, f"doc{i // 25}")] for i in range(100)]
        hints = []
        subtitles.keep_captions(frames, self.SHAPE, hint=hints.append)
        self.assertEqual(hints, ["bas"])

    def test_no_zone_hint_when_the_kept_text_fits_one_zone(self):
        document = [piece(50, 40, "Fait à : Paris"), piece(50, 60, "Signature")]
        frames = [[piece(50, 160, f"mot{i // 5}")] + document * (20 <= i < 60) for i in range(100)]
        hints = []
        subtitles.keep_captions(frames, self.SHAPE, hint=hints.append)
        self.assertEqual(hints, [])

    def test_no_zone_hint_when_captions_are_as_rich_in_two_places(self):
        frames = [[piece(50, 40, f"haut{i // 5}"), piece(50, 160, f"bas{i // 5}")] for i in range(100)]
        hints = []
        subtitles.keep_captions(frames, self.SHAPE, hint=hints.append)
        self.assertEqual(hints, [])

    def test_no_text_gives_no_piece(self):
        self.assertEqual(subtitles.keep_captions([[], []], self.SHAPE), [[], []])


class ReadSubtitlesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = make_video(Path(cls.tmp.name) / "vertical.mp4")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_reading_calls_the_engine_only_on_changed_frames(self):
        calls = []

        def engine(frame):
            calls.append(frame)
            return [piece(180, 100, "ON Y VA")] if frame.mean() > 10 else []

        cues = subtitles.read_subtitles(self.video, "bas", engine=engine)
        self.assertEqual(len(calls), 3)
        self.assertEqual([(round(c.start, 1), round(c.end, 1), c.text) for c in cues], [(1.0, 2.0, "ON Y VA")])

    def test_progress_reports_the_seconds_read(self):
        seen = []
        subtitles.read_subtitles(self.video, "bas", engine=lambda frame: [], progress=seen.append)
        self.assertEqual(seen[-1], 3.0)

    @unittest.skipUnless(cuda_available() and Path(BOLD_FONT).is_file(), "carte graphique ou police absente")
    def test_the_whole_frame_record_is_limited_to_the_caption_zone_when_decor_spills_over(self):
        noise = [np.random.default_rng(i).integers(0, 256, (200, 100), dtype=np.uint8) for i in range(100)]
        calls = iter(range(100))

        def engine(frame):
            i = next(calls)
            return [piece(50, 160, WORDS[i // 5]), piece(50, 40, f"doc{i // 25}")]
        applied = []
        with patch.object(subtitles, "sample_frames", return_value=zip([i / 10 for i in range(100)], noise)):
            cues = subtitles.read_subtitles(self.video, "ecran", engine=engine,
                                            on_zone=lambda zone, full: applied.append((zone, full)))
        self.assertEqual({cue.text for cue in cues}, set(WORDS))
        self.assertEqual(applied[0][0], "bas")
        self.assertTrue(any("doc" in cue.text for cue in applied[0][1]))

    def test_real_engine_reads_a_rendered_caption(self):
        image = Image.new("L", (720, 240), 0)
        ImageDraw.Draw(image).text((40, 80), "Bonjour à tous", fill=255, font=ImageFont.truetype(BOLD_FONT, 64))
        text, confidence = subtitles.join_lines(subtitles.ocr_engine()(np.asarray(image)))
        self.assertEqual(subtitles.normalize(text), "bonjour à tous")
        self.assertGreater(confidence, 0.5)


if __name__ == "__main__":
    unittest.main()
