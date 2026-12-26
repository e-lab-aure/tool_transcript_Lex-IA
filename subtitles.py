"""Lecture des sous-titres incrustes dans une video.

FFmpeg livre les images de la zone choisie a cadence fixe ; seules les images
qui changent passent au moteur de lecture, puis les lectures sont fusionnees
en sous-titres horodates.
"""

import difflib
import functools
import json
import logging
import re
import subprocess
import tempfile
import threading
import time
from collections import Counter, defaultdict, namedtuple
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

FFMPEG_BIN = "ffmpeg"
FFPROBE_BIN = "ffprobe"
MEDIA_TIMEOUT = 300  # secondes sans aucune image avant d'abandonner FFmpeg

# Fractions verticales de l'image ; None : image entiere. Des moities qui se chevauchent, et non
# des tiers : les sous-titres des reseaux sociaux tombent souvent vers 60-80 % de la hauteur.
ZONES: dict[str, tuple[float, float] | None] = {
    "ecran": None,
    "haut": (0.0, 0.5),
    "milieu": (0.25, 0.75),
    "bas": (0.5, 1.0),
}
SAMPLE_FPS = 10   # un sous-titre de reseau social peut ne rester qu'un tiers de seconde
MAX_WIDTH = 720
FINGERPRINT_WIDTH = 64
CHANGE_THRESHOLD = 4.0  # ecart moyen sur 0-255 entre deux empreintes
SIMILARITY = 0.8        # au-dessus, deux lectures sont le meme texte mal lu

# Texte de decor : revient au meme endroit sur au moins la moitie de la video, en au moins
# 5 apparitions separees (un tee-shirt masque par moments). Un vrai sous-titre repete
# dans une video n'apparait que 2 ou 3 fois (mesure : docs/evaluation-ocr.md).
STATIC_CELLS = 10        # grille de positions, en dixiemes de largeur et de hauteur
STATIC_SPAN = 0.5
STATIC_RUNS = 5
STATIC_GAP = 3           # images sans le texte qui separent deux apparitions
VARIANT_SIMILARITY = 0.6  # lectures voisines d'un meme decor ("RIS", "AIS", "CAIS")

# Bandes des sous-titres : une video place ses sous-titres aux memes hauteurs et en affiche
# des dizaines, alors qu'un document filme s'etale sur plusieurs lignes qui ne changent pas.
# On compte par bande les textes differents qui ont au moins une lettre (un chrono ou un
# compteur n'en a pas) et on garde les bandes qui en ont au moins 20 % de la plus riche, avec
# leurs voisines. Sous 8 textes dans la plus riche (extrait court, long carton), rien n'est
# ecarte : trop peu pour distinguer les sous-titres du decor (mesure : docs/evaluation-ocr.md).
CAPTION_ROW = 0.05
CAPTION_SHARE = 0.2
CAPTION_MIN_TEXTS = 8
# Sur l'image entiere, une zone n'est appliquee que si le texte garde hors d'elle a moins de
# la moitie des textes de la bande la plus riche : sinon c'est sans doute une seconde bande de
# sous-titres ("Finances" en a deux aussi riches), et la zone la couperait.
CAPTION_HINT_SHARE = 0.5

OCR_LABEL = "PaddleOCR PP-OCRv5 latin (RapidOCR 3.10.1)"

logger = logging.getLogger(__name__)

Reading = namedtuple("Reading", "time text confidence")
Cue = namedtuple("Cue", "start end text")


class SubtitleError(Exception):
    """Echec prevu de la lecture, dont le message peut etre montre tel quel."""


def _probe(path: Path) -> tuple[int, int, float]:
    result = subprocess.run(
        [FFPROBE_BIN, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=MEDIA_TIMEOUT)
    if result.returncode != 0:
        raise SubtitleError("Fichier vidéo illisible.")
    info = json.loads(result.stdout or "{}")
    streams = info.get("streams") or []
    if not streams or not streams[0].get("width"):
        raise SubtitleError("Aucune image vidéo dans ce fichier.")
    duration = float(info.get("format", {}).get("duration") or 0)
    return int(streams[0]["width"]), int(streams[0]["height"]), duration


def video_duration(path: Path) -> float:
    """Duree de la video en secondes ; SubtitleError si le fichier n'a pas d'image."""
    return _probe(path)[2]


def _output_size(width: int, height: int, zone: str) -> tuple[int, int, int, int]:
    """Bande recadree (y, hauteur) puis taille de sortie (largeur, hauteur), toutes paires."""
    bounds = ZONES[zone]
    if bounds is None:
        y, crop_height = 0, height // 2 * 2
    else:
        y = int(height * bounds[0]) // 2 * 2
        crop_height = (int(height * bounds[1]) - y) // 2 * 2
    out_width = min(MAX_WIDTH, width) // 2 * 2
    # Meme arrondi que le "-2" de scale : hauteur proportionnelle, ramenee au pair le plus proche.
    out_height = max(2, round(crop_height * out_width / width / 2) * 2)
    return y, crop_height, out_width, out_height


def sample_frames(path: Path, zone: str, start: float = 0, end: float | None = None
                  ) -> Iterator[tuple[float, np.ndarray]]:
    """Images de la zone en niveaux de gris, SAMPLE_FPS par seconde, avec leur temps dans la video."""
    width, height, _ = _probe(path)
    y, crop_height, out_width, out_height = _output_size(width, height, zone)
    cmd = [FFMPEG_BIN, "-v", "error", "-nostdin"]
    if start:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(path)]
    if end is not None:
        cmd += ["-t", str(end - start)]
    cmd += ["-an", "-vf",
            f"fps={SAMPLE_FPS},crop=iw:{crop_height}:0:{y},scale={out_width}:{out_height},format=gray",
            "-f", "rawvideo", "pipe:1"]
    frame_size = out_width * out_height
    with tempfile.TemporaryFile() as errors, \
            subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors) as proc:
        last_data = [time.monotonic()]
        done = threading.Event()

        def watchdog():
            while not done.wait(5):
                if time.monotonic() - last_data[0] > MEDIA_TIMEOUT:
                    proc.kill()
                    return

        threading.Thread(target=watchdog, daemon=True).start()
        try:
            index = 0
            while True:
                chunk = proc.stdout.read(frame_size)
                if len(chunk) < frame_size:
                    break
                last_data[0] = time.monotonic()
                yield start + index / SAMPLE_FPS, np.frombuffer(chunk, np.uint8).reshape(out_height, out_width)
                index += 1
        finally:
            done.set()
            if proc.poll() is None:
                proc.kill()
        proc.wait()
        if proc.returncode != 0:
            # Un releve tronque passerait pour complet : la lecture echoue, la cause reste au journal.
            errors.seek(0)
            logger.warning("FFmpeg s'est arrete (code %s) apres %d images : %s", proc.returncode, index,
                           errors.read()[-2000:].decode("utf-8", "replace").strip())
            raise SubtitleError("Lecture de la vidéo impossible." if index == 0
                                else "Lecture de la vidéo interrompue avant la fin.")


def _fingerprint(frame: np.ndarray) -> np.ndarray:
    block = max(1, frame.shape[1] // FINGERPRINT_WIDTH)
    rows, cols = frame.shape[0] // block, frame.shape[1] // block
    trimmed = frame[:rows * block, :cols * block].astype(np.float32)
    return trimmed.reshape(rows, block, cols, block).mean(axis=(1, 3))


def changed(previous: np.ndarray | None, frame: np.ndarray) -> bool:
    """Vrai si la zone a assez change depuis l'image precedente pour meriter une lecture."""
    if previous is None:
        return True
    return float(np.abs(_fingerprint(frame) - _fingerprint(previous)).mean()) > CHANGE_THRESHOLD


def normalize(text: str) -> str:
    """Texte compare sans casse, ponctuation ni espaces multiples."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _extends(longer: str, shorter: str) -> bool:
    return longer.startswith(shorter + " ")


def merge_readings(readings: list[Reading], step: float = 1 / SAMPLE_FPS) -> list[Cue]:
    """Fusionne une lecture par image en sous-titres, sans doublon ni morceau tronque."""
    cues, current = [], None

    def close():
        if current and current["seen"] > 1:
            counts, confidence = current["counts"], current["confidence"]
            text = max(counts, key=lambda t: (counts[t], confidence[t]))
            cues.append(Cue(current["start"], current["last"] + step, text))

    def open_cue(reading):
        return {"start": reading.time, "last": reading.time, "text": reading.text, "seen": 1,
                "counts": Counter({reading.text: 1}), "confidence": {reading.text: reading.confidence}}

    for reading in readings:
        text = normalize(reading.text)
        if not any(ch.isalpha() for ch in text):
            close()
            current = None
            continue
        if current is None:
            current = open_cue(reading)
            continue
        ongoing = normalize(current["text"])
        if _extends(text, ongoing):
            # Apparition mot a mot : la version la plus longue remplace la precedente.
            current.update(text=reading.text, counts=Counter({reading.text: 1}),
                           confidence={reading.text: reading.confidence})
        elif _extends(ongoing, text):
            pass  # lecture tronquee d'un texte deja plus long : elle prolonge sans compter
        elif text == ongoing or difflib.SequenceMatcher(None, text, ongoing).ratio() >= SIMILARITY:
            current["counts"][reading.text] += 1
            best = current["confidence"].get(reading.text, 0.0)
            current["confidence"][reading.text] = max(best, reading.confidence)
        else:
            close()
            current = open_cue(reading)
            continue
        current["last"] = reading.time
        current["seen"] += 1
    close()
    return cues


def join_lines(pieces) -> tuple[str, float]:
    """Remet les morceaux lus (boite, texte, confiance) dans l'ordre de lecture ; rend le texte et la confiance moyenne."""
    if not pieces:
        return "", 0.0
    placed = []
    for box, text, confidence in pieces:
        ys = [point[1] for point in box]
        placed.append(((min(ys) + max(ys)) / 2, max(ys) - min(ys), min(point[0] for point in box), text, confidence))
    placed.sort()
    lines, line = [], [placed[0]]
    for piece in placed[1:]:
        # Meme ligne si le centre est a moins d'une demi-hauteur de celui de la ligne en cours.
        if abs(piece[0] - line[0][0]) < max(piece[1], line[0][1]) / 2:
            line.append(piece)
        else:
            lines.append(line)
            line = [piece]
    lines.append(line)
    text = " ".join(" ".join(piece[3] for row in lines for piece in sorted(row, key=lambda p: p[2])).split())
    return text, sum(piece[4] for piece in placed) / len(placed)


@functools.cache
def ocr_engine() -> Callable[[np.ndarray], list]:
    """Moteur de lecture charge une fois sur la carte graphique ; rend les morceaux (boite, texte, confiance)."""
    import torch  # noqa: F401  charge les DLL CUDA 12 de PyTorch, reutilisees par ONNX Runtime
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

    reader = RapidOCR(params={
        "EngineConfig.onnxruntime.use_cuda": True, "Global.log_level": "warning",
        "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.lang_type": LangRec.LATIN, "Rec.model_type": ModelType.MOBILE,
    })

    def read(frame: np.ndarray) -> list:
        result = reader(np.stack([frame] * 3, axis=-1))
        if result.txts is None:
            return []
        return list(zip(result.boxes.tolist(), result.txts, (float(score) for score in result.scores)))

    return read


def _cell(box, shape: tuple[int, int]) -> tuple[int, int]:
    height, width = shape
    cx = sum(point[0] for point in box) / len(box)
    cy = sum(point[1] for point in box) / len(box)
    return round(cx / width * STATIC_CELLS), round(cy / height * STATIC_CELLS)


def static_text(frames: list[list], shape: tuple[int, int]) -> set[tuple[int, int, str]]:
    """Textes de decor (case, texte normalise) parmi les morceaux lus image par image."""
    seen = defaultdict(list)
    for index, pieces in enumerate(frames):
        for box, text, _ in pieces:
            seen[(*_cell(box, shape), normalize(text))].append(index)
    static = set()
    for key, indices in seen.items():
        runs = 1 + sum(1 for a, b in zip(indices, indices[1:]) if b - a > STATIC_GAP)
        if runs >= STATIC_RUNS and indices[-1] - indices[0] + 1 >= STATIC_SPAN * len(frames):
            static.add(key)
    return static


def drop_static(pieces: list, static: set[tuple[int, int, str]], shape: tuple[int, int]) -> list:
    """Retire les morceaux de decor et leurs lectures voisines au meme endroit."""
    if not static:
        return pieces
    kept = []
    for piece in pieces:
        cell, text = _cell(piece[0], shape), normalize(piece[1])
        if not any(cell == (x, y) and (decor == text or difflib.SequenceMatcher(None, decor, text).ratio()
                                       >= VARIANT_SIMILARITY) for x, y, decor in static):
            kept.append(piece)
    return kept


def _row(box, shape: tuple[int, int]) -> int:
    cy = sum(point[1] for point in box) / len(box)
    return round(cy / shape[0] / CAPTION_ROW)


def caption_counts(frames: list[list], shape: tuple[int, int]) -> Counter:
    """Nombre de textes differents, avec au moins une lettre, par bande horizontale."""
    texts = {(_row(box, shape), normalize(text))
             for pieces in frames for box, text, _ in pieces if any(char.isalpha() for char in text)}
    return Counter(row for row, _ in texts)


def caption_rows(counts: Counter) -> set[int] | None:
    """Bandes riches en textes differents, avec leurs voisines : celles des sous-titres.

    None quand la bande la plus riche a trop peu de textes pour trancher.
    """
    if not counts or max(counts.values()) < CAPTION_MIN_TEXTS:
        return None
    top = max(counts.values())
    return {row + step for row, count in counts.items() if count >= CAPTION_SHARE * top for step in (-1, 0, 1)}


def caption_zone(counts: Counter, rows: set[int]) -> str | None:
    """Zone centree sur la bande la plus riche, quand du texte plus pauvre deborde de cette zone.

    Le texte qui deborde est souvent du decor (document filme) ; il peut aussi etre un
    sous-titre place ailleurs, d'ou le releve de l'image entiere garde a cote.
    """
    middle = max(counts, key=counts.get) * CAPTION_ROW
    zone = min(("haut", "milieu", "bas"), key=lambda name: abs(sum(ZONES[name]) / 2 - middle))
    low, high = ZONES[zone]
    outside = [counts[row] for row in rows if counts[row] and not low <= row * CAPTION_ROW <= high]
    return zone if outside and max(outside) < CAPTION_HINT_SHARE * max(counts.values()) else None


def keep_caption_rows(pieces: list, rows: set[int], shape: tuple[int, int]) -> list:
    """Morceaux places dans les bandes des sous-titres."""
    return [piece for piece in pieces if _row(piece[0], shape) in rows]


def keep_captions(frames: list[list], shape: tuple[int, int],
                  hint: Callable[[str], None] | None = None) -> list[list]:
    """Morceaux de chaque image, sans le decor fixe ni le texte hors des bandes des sous-titres.

    Le decor fixe part en premier : ses variantes de lecture ("AIS", "RIS") compteraient
    comme autant d'apparitions et feraient passer sa bande devant celle des sous-titres.
    hint recoit la zone ou lire les sous-titres, s'il y en a une.
    """
    static = static_text(frames, shape)
    frames = [drop_static(found, static, shape) for found in frames]
    counts = caption_counts(frames, shape)
    rows = caption_rows(counts)
    if rows is None:
        return frames
    if hint and (zone := caption_zone(counts, rows)):
        hint(zone)
    return [keep_caption_rows(found, rows, shape) for found in frames]


def zone_frames(frames: list[list], shape: tuple[int, int], zone: str) -> tuple[list[list], tuple[int, int]]:
    """Morceaux places dans la zone, en coordonnees de la zone, comme si on n'avait lu qu'elle."""
    low, high = ZONES[zone]
    top = low * shape[0]
    inside = [[([[x, y - top] for x, y in box], text, confidence) for box, text, confidence in pieces
               if low <= sum(point[1] for point in box) / len(box) / shape[0] <= high] for pieces in frames]
    return inside, (round((high - low) * shape[0]), shape[1])


def read_subtitles(path: Path, zone: str, start: float = 0, end: float | None = None,
                   engine: Callable[[np.ndarray], list] | None = None,
                   progress: Callable[[float], None] | None = None,
                   on_zone: Callable[[str, list[Cue]], None] | None = None) -> list[Cue]:
    """Releve des sous-titres incrustes ; seules les images qui changent passent au moteur.

    Sur l'image entiere, quand du decor deborde nettement de la bande des sous-titres (voir
    caption_zone), le releve rendu est celui de leur zone, refiltre sans relire la video, et
    on_zone recoit cette zone et le releve de l'image entiere.
    """
    engine = engine or ocr_engine()
    times, frames, pieces, previous, reported = [], [], [], None, 0
    for moment, frame in sample_frames(path, zone, start, end):
        if changed(previous, frame):
            pieces = engine(frame)
        previous = frame
        times.append(moment)
        frames.append(pieces)
        if progress and int(moment - start) > reported:
            reported = int(moment - start)
            progress(float(reported))
    if progress:
        progress(len(times) / SAMPLE_FPS)
    if not frames:
        return []
    shape = previous.shape
    hints = []
    cues = _record(times, keep_captions(frames, shape, hints.append if zone == "ecran" else None))
    if not hints:
        return cues
    if on_zone:
        on_zone(hints[0], cues)
    return _record(times, keep_captions(*zone_frames(frames, shape, hints[0])))


def _record(times: list[float], frames: list[list]) -> list[Cue]:
    return merge_readings([Reading(moment, *join_lines(found)) for moment, found in zip(times, frames)])
