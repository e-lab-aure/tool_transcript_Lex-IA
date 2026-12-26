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


def ppocr_v6_engine():
    """Variante mesuree puis ecartee : detection et reconnaissance PP-OCRv6 multilingues."""
    import torch  # noqa: F401  charge les DLL CUDA 12 de PyTorch, reutilisees par ONNX Runtime
    from rapidocr import RapidOCR

    reader = RapidOCR(params={"EngineConfig.onnxruntime.use_cuda": True, "Global.log_level": "warning"})

    def read(frame):
        result = reader(np.stack([frame] * 3, axis=-1))
        if result.txts is None:
            return []
        return list(zip(result.boxes.tolist(), result.txts, (float(score) for score in result.scores)))

    return read


# EasyOCR, mesure aussi (docs/evaluation-ocr.md), a ete retire avec son paquet.
ENGINES = {"rapidocr": ppocr_v6_engine, "rapidocr-v5": subtitles.ocr_engine}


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
    read = ENGINES[args.engine]()
    reads = 0

    def engine(frame):
        nonlocal reads
        reads += 1
        return read(frame)

    began = time.perf_counter()
    cues = subtitles.read_subtitles(args.video, args.zone, engine=engine)
    elapsed = time.perf_counter() - began
    used = memory.stop()

    for cue in cues:
        print(f"{int(cue.start // 60):02d}:{cue.start % 60:04.1f} - {cue.end % 60:04.1f}  {cue.text}")
    print(f"\n{len(cues)} sous-titres, {reads} images lues, "
          f"lecture {elapsed:.1f} s (chargement {began - loaded:.1f} s), memoire GPU +{used} Mio")


if __name__ == "__main__":
    main()
