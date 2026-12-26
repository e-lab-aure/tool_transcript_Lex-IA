"""Compare les moteurs de lecture sur une video : sous-titres lus, duree et memoire GPU."""

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import subtitles  # noqa: E402


def rapidocr_engine(version: str):
    import torch  # noqa: F401  charge les DLL CUDA 12 de PyTorch, reutilisees par ONNX Runtime
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

    params = {"EngineConfig.onnxruntime.use_cuda": True, "Global.log_level": "warning"}
    if version == "v5":
        params.update({"Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.lang_type": LangRec.LATIN,
                       "Rec.model_type": ModelType.MOBILE})
    reader = RapidOCR(params=params)

    def read(frame):
        result = reader(np.stack([frame] * 3, axis=-1))
        if result.txts is None:
            return "", 0.0
        return subtitles.join_lines(list(zip(result.boxes.tolist(), result.txts, result.scores)))

    return read


# EasyOCR, mesure aussi (docs/evaluation-ocr.md), a ete retire avec son paquet.
ENGINES = {"rapidocr": lambda: rapidocr_engine("v6"), "rapidocr-v5": lambda: rapidocr_engine("v5")}


class GpuMemory:
    """Releve la memoire GPU utilisee pendant la lecture, tous processus confondus."""

    def __init__(self):
        self.peak = self.baseline = self._used()
        self._stop = threading.Event()
        threading.Thread(target=self._watch, daemon=True).start()

    @staticmethod
    def _used() -> int:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return int(out.split()[0])

    def _watch(self):
        while not self._stop.wait(0.2):
            self.peak = max(self.peak, self._used())

    def stop(self) -> int:
        self._stop.set()
        return self.peak - self.baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--engine", choices=ENGINES, required=True)
    parser.add_argument("--zone", choices=subtitles.ZONES, default="ecran")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    memory = GpuMemory()
    loaded = time.perf_counter()
    engine = ENGINES[args.engine]()
    began = time.perf_counter()
    readings, previous, last, reads = [], None, ("", 0.0), 0
    for moment, frame in subtitles.sample_frames(args.video, args.zone):
        if subtitles.changed(previous, frame):
            last = engine(frame)
            reads += 1
        previous = frame
        readings.append(subtitles.Reading(moment, *last))
    elapsed = time.perf_counter() - began
    cues = subtitles.merge_readings(readings)
    used = memory.stop()

    for cue in cues:
        print(f"{int(cue.start // 60):02d}:{cue.start % 60:04.1f} - {cue.end % 60:04.1f}  {cue.text}")
    print(f"\n{len(cues)} sous-titres, {reads} images lues sur {len(readings)}, "
          f"lecture {elapsed:.1f} s (chargement {began - loaded:.1f} s), memoire GPU +{used} Mio")


if __name__ == "__main__":
    main()
