import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

import subtitles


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
        self.assertEqual(frames[0][1].shape, (214, 360))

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
        with self.assertRaisesRegex(ValueError, "Aucune image vidéo"):
            subtitles.video_duration(self.wav)


if __name__ == "__main__":
    unittest.main()
