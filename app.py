import base64
import functools
import html
import io
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import warnings
import zipfile
from collections import deque
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from urllib.parse import urlsplit

import numpy as np
import soundfile as sf
from dotenv import load_dotenv
from flask import Flask, request, jsonify, send_from_directory, send_file
from werkzeug.exceptions import HTTPException

import subtitles

load_dotenv(Path(__file__).with_name(".env"))

app = Flask(__name__, static_folder=None)
STATIC_DIR = Path(__file__).with_name("static")
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024
LIVE_UPLOAD_LIMIT = 16 * 1024 * 1024
LIVE_MAX_SECONDS = 120
MAX_AUDIO_SECONDS = 4 * 3600
MAX_CLIP_POSITION = 359999  # 99:59:59
MEDIA_TIMEOUT = 300
DOWNLOAD_TIMEOUT = 1800

SERVER_PORT = 5000


def ensure_port_free(port: int) -> None:
    """
    Evite de charger les modeles si un serveur ecoute deja sur le port.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            print(f"❌ Le port {port} est déjà utilisé : un serveur LEX-IA tourne probablement déjà "
                  "(icône de notification ou autre console). Arrêtez-le avant de relancer.")
            sys.exit(1)


# ---------------------------------------------------------------------------
# Binaires
# ---------------------------------------------------------------------------
YTDLP_BIN = [sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist",
             "--socket-timeout", "30", "--retries", "3"]
YTDLP_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8",
             "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")}
FFMPEG_BIN = "ffmpeg"
SITE_BLOCKED = ("Le site bloque pour l'instant les téléchargements depuis cet ordinateur, souvent après de nombreuses "
                "demandes. Le lien n'est pas en cause : réessayez plus tard.")


def _site_blocks(output: str) -> bool:
    """Vrai si yt-dlp rapporte un controle anti-robot ou une limite de debit, et non un mauvais lien."""
    return "not a bot" in output or "HTTP Error 429" in output


def _installed_ytdlp_version() -> str | None:
    try:
        return version("yt-dlp")
    except PackageNotFoundError:
        return None


def _update_ytdlp() -> None:
    if os.environ.get("LEXIA_SKIP_YTDLP_UPDATE", "").strip() == "1":
        return
    if sys.prefix == sys.base_prefix:
        app.logger.warning("Mise à jour de yt-dlp ignorée hors environnement virtuel.")
        return
    print("Vérification de la mise à jour de yt-dlp...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--upgrade", "--quiet",
             "--disable-pip-version-check", "--no-input", "--only-binary", ":all:",
             "--upgrade-strategy", "only-if-needed", "--timeout", "5", "--retries", "1",
             "yt-dlp[default,deno]"],
            check=True, capture_output=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        app.logger.warning("Mise à jour de yt-dlp non terminée (%s). Démarrage maintenu.", type(exc).__name__)
    installed = _installed_ytdlp_version() or "indisponible"
    print(f"yt-dlp {installed}")


# ---------------------------------------------------------------------------
# Modeles
# ---------------------------------------------------------------------------
gpu_lock = threading.Lock()


ASR_MODEL = "CohereLabs/cohere-transcribe-2.0"
ASR_REVISION = "48365bd792a8542f8a833ee468c261106a9dc80d"
ASR_LABEL = "Cohere Transcribe 2"


@functools.cache
def _asr_model():
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(ASR_MODEL, revision=ASR_REVISION)
    # Les noyaux optimises telecharges depuis le Hub exigent triton, absent sous Windows.
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        ASR_MODEL, revision=ASR_REVISION, dtype=torch.bfloat16, use_kernels=False,
    )
    return processor, model.to("cuda").eval()

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000
ASR_WINDOW_SECS = 300      # le modele redecoupe lui-meme chaque fenetre en passages de 35 s
ASR_CUT_SEARCH_SECS = 10

# Les 14 langues de Cohere Transcribe 2.
SUPPORTED_LANGUAGES = {
    "auto": "Détection automatique",
    "fr":   "Français",
    "en":   "Anglais",
    "de":   "Allemand",
    "es":   "Espagnol",
    "it":   "Italien",
    "pt":   "Portugais",
    "nl":   "Néerlandais",
    "pl":   "Polonais",
    "el":   "Grec",
    "zh":   "Chinois",
    "ja":   "Japonais",
    "ko":   "Coréen",
    "vi":   "Vietnamien",
    "ar":   "Arabe",
}

# ---------------------------------------------------------------------------
# Store des jobs
# ---------------------------------------------------------------------------
jobs: dict          = {}
_speaker_clips: dict = {}  # job_id -> {speaker_id: chemin MP3 extrait}
_speaker_vectors: dict = {}  # job_id -> empreintes temporaires, non incluses dans les exports
_video_files: dict  = {}  # job_id -> chemin de la video telechargee
jobs_lock = threading.Lock()
finished_at: dict = {}
JOB_TTL = 24 * 3600
MAX_LOGS = 256
JOB_ROOT = Path(tempfile.gettempdir()) / "LEX-IA-jobs"
transcription_slots = threading.BoundedSemaphore(4)
video_slots = threading.BoundedSemaphore(2)
live_slot = threading.Lock()
transcription_queue = Queue()
worker_lock = threading.Lock()
worker_started = False

VIDEO_QUALITIES = {"best": None, "1080": 1080, "720": 720, "480": 480, "240": 240}
# Son seul : AAC tel quel quand le site en propose, MP3 garde, le reste converti en M4A.
AUDIO_ONLY_FORMAT = ["-f", "ba[ext=m4a]/ba/b", "-x", "--audio-format", "mp3>mp3/m4a"]


def _job_directory(job_id: str) -> Path:
    return JOB_ROOT / str(uuid.UUID(job_id))


def _remove_job_directory(job_id: str) -> None:
    try:
        path = _job_directory(job_id)
        if path.resolve().parent == JOB_ROOT.resolve():
            shutil.rmtree(path)
    except FileNotFoundError:
        pass
    except OSError:
        app.logger.warning("Nettoyage impossible pour le job %s", job_id)


def _purge_jobs() -> None:
    now = time.time()
    with jobs_lock:
        expired = [job_id for job_id, end in finished_at.items() if now - end >= JOB_TTL]
        for job_id in expired:
            for store in (jobs, finished_at, _speaker_clips, _speaker_vectors, _video_files):
                store.pop(job_id, None)
        known = set(jobs)
    for job_id in expired:
        _remove_job_directory(job_id)
    # Reprendre aussi les fichiers abandonnes par un arret force.
    for path in JOB_ROOT.iterdir():
        if path.name in known:
            continue
        try:
            if str(uuid.UUID(path.name)) == path.name and now - path.stat().st_mtime >= JOB_TTL:
                _remove_job_directory(path.name)
        except (ValueError, FileNotFoundError):
            continue


def _cleanup_loop() -> None:
    while True:
        try:
            _purge_jobs()
        except OSError:
            app.logger.exception("Impossible de nettoyer les fichiers de travail")
        time.sleep(300)


RESULT_FILE = "result.json"


def _save_result(job_id: str) -> None:
    """Garde un resultat termine sur le disque : un redemarrage du serveur ne le perd pas avant son expiration."""
    with jobs_lock:
        job = {key: value for key, value in jobs[job_id].items() if key not in ("logs", "log_count")}
        video = _video_files.get(job_id)
        # Noms de fichiers seulement : au redemarrage, ils sont cherches dans le dossier du resultat.
        files = {"video": video.name if video else None,
                 "clips": {speaker: Path(clip).name for speaker, clip in _speaker_clips.get(job_id, {}).items()},
                 "vectors": _speaker_vectors.get(job_id, {})}
    try:
        (_job_directory(job_id) / RESULT_FILE).write_text(
            json.dumps({"job": job, "files": files}, ensure_ascii=False, default=str), encoding="utf-8")
    except OSError:
        app.logger.exception("Sauvegarde du resultat impossible pour le job %s", job_id)


def _restore_results() -> int:
    """Recharge au demarrage les resultats sauvegardes qui n'ont pas encore expire."""
    restored = 0
    for path in JOB_ROOT.glob(f"*/{RESULT_FILE}"):
        directory = path.parent
        try:
            job_id = str(uuid.UUID(directory.name))
            saved = json.loads(path.read_text(encoding="utf-8"))
            job, files = saved["job"], saved["files"]
            # Un chemin enregistre n'est jamais suivi : seul son nom compte, dans le dossier du resultat.
            video = directory / Path(files["video"]).name if files["video"] else None
            clips = {speaker: directory / Path(clip).name for speaker, clip in files["clips"].items()}
            vectors = files["vectors"]
            job.update(logs=deque(maxlen=MAX_LOGS), log_count=0)
            ended = path.stat().st_mtime
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            app.logger.warning("Resultat illisible ignore : %s", directory.name)
            continue
        if time.time() - ended >= JOB_TTL:
            continue
        job["audio_available"] = (directory / VOICE_FILE).is_file()
        if job.get("rediarize_available"):
            job["rediarize_available"] = job["audio_available"]
        if job.get("voice_samples_available"):
            job["voice_samples_available"] = _voice_samples_ready(directory)
        with jobs_lock:
            jobs[job_id], finished_at[job_id] = job, ended
            if video is not None and video.is_file():
                _video_files[job_id] = video
            _speaker_clips[job_id] = {speaker: str(clip) for speaker, clip in clips.items() if clip.is_file()}
            _speaker_vectors[job_id] = vectors
        restored += 1
    return restored


def _execute_job(job_id, target, args, slots) -> None:
    try:
        target(job_id, *args)
    except subprocess.TimeoutExpired:
        _fail_job(job_id, "Le téléchargement ou la conversion a dépassé le délai maximal.")
    except Exception:
        app.logger.exception("Echec du job %s", job_id)
        _fail_job(job_id, "Le traitement a échoué. Consultez le journal du serveur.")
    finally:
        if jobs[job_id]["status"] == "error":
            _remove_job_directory(job_id)
        try:
            os.utime(_job_directory(job_id))
        except FileNotFoundError:
            pass
        except OSError:
            app.logger.warning("Horodatage impossible pour le job %s", job_id)
        with jobs_lock:
            finished_at[job_id] = time.time()
        if jobs[job_id]["status"] == "done":
            _save_result(job_id)
        slots.release()


def _transcription_worker() -> None:
    while True:
        task = transcription_queue.get()
        _execute_job(*task)
        transcription_queue.task_done()


def _submit_job(job_id, job, target, args, slots) -> None:
    global worker_started
    with jobs_lock:
        jobs[job_id] = job
    task = (job_id, target, args, slots)
    try:
        if slots is transcription_slots:
            with worker_lock:
                if not worker_started:
                    threading.Thread(target=_transcription_worker, daemon=True).start()
                    worker_started = True
            transcription_queue.put(task)
        else:
            threading.Thread(target=_execute_job, args=task, daemon=True).start()
    except Exception:
        with jobs_lock:
            jobs.pop(job_id, None)
        raise


def _new_job(title: str | None = None, kind: str = "transcription") -> dict:
    return {
        "kind":       kind,
        "status":     "queued",
        "title":      title,
        "transcript": None,
        "language":   None,
        "model_used": None,
        "diarized":        False,
        "diarization_warning": None,
        "rediarize_available": False,
        "speaker_options": {},
        "diarization_turns": [],
        "diarization_raw_turns": None,
        "diarization_overlaps": [],
        "audio_available": False,
        "test_mode":       0,
        "source_range":    None,
        "speakers":        [],
        "segments":        [],
        "duration_secs":   None,
        "error":           None,
        "logs":            deque(maxlen=MAX_LOGS),
        "log_count":       0,
        "processed_secs":  None,
        "voice_samples_available": False,
    }


def log(job_id: str, msg: str, level: str = "info") -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    with jobs_lock:
        job = jobs[job_id]
        job["logs"].append({"ts": ts, "msg": msg, "level": level})
        job["log_count"] += 1
    print(f"[{ts}] [{level.upper()}] {msg}")


def _fail_job(job_id: str, msg: str) -> None:
    log(job_id, msg, "error")
    jobs[job_id]["status"] = "error"
    jobs[job_id]["error"]  = msg


def _finish_job(job_id: str, transcript: str, detected_lang: str, model_used: str) -> None:
    log(job_id, f"Transcription terminée : {len(transcript.split())} mots", "success")
    log(job_id, f"Modèle utilisé : {model_used}", "info")
    jobs[job_id].update({
        "status":     "done",
        "transcript": transcript,
        "language":   detected_lang,
        "model_used": model_used,
    })


# ---------------------------------------------------------------------------
# Helpers audio
# ---------------------------------------------------------------------------

def convert_to_wav(src_path: str, dst_path: str, limit: int, start: int = 0,
                   sample_rate: int | None = SAMPLE_RATE) -> None:
    """Extrait la premiere piste audio en mono ; sample_rate=None garde la frequence d'origine."""
    seek = ["-ss", str(start)] if start else []
    resample = ["-ar", str(sample_rate)] if sample_rate else []
    subprocess.run(
        [FFMPEG_BIN, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
         "-protocol_whitelist", "file,pipe",
         "-format_whitelist", "wav,mp3,flac,ogg,aac,mov,matroska,webm,avi,asf,mpeg,mpegts,aiff",
         *seek, "-i", src_path, "-map", "0:a:0",
         # 16 bits : la precision des echantillons de voix ; en 24 bits, le FLAC pese plus du double.
         "-t", str(limit), *resample, "-ac", "1", "-sample_fmt", "s16", dst_path],
        capture_output=True,
        check=True,
        timeout=MEDIA_TIMEOUT,
    )


def preprocess_audio(wav_path: str, job_id: str | None = None) -> None:
    """
    Chaine DSP en place : passe-bande 100-8 kHz, reduction de bruit,
    normalisation RMS -20 dBFS et limitation des cretes.
    """
    from scipy.signal import butter, sosfilt
    import noisereduce as nr

    if job_id:
        log(job_id, "Prétraitement audio (filtre, débruitage, normalisation)...", "step")

    audio, sr = sf.read(wav_path, dtype="float32")
    if len(audio) < 2048:
        return

    # Passe-bande 100-8000 Hz — shaping doux sur la plage voix
    nyq   = sr / 2.0
    audio = sosfilt(butter(2, [100.0, min(7999.0, nyq - 1)], btype="bandpass", fs=sr, output="sos"), audio)

    # Reduction de bruit spectral stationnaire (spectral gating, 75%)
    audio = nr.reduce_noise(y=audio, sr=sr, stationary=True, prop_decrease=0.75, n_fft=1024, n_jobs=1)

    # Normalisation RMS vers -20 dBFS
    rms = np.sqrt(np.mean(audio ** 2))
    if rms > 1e-9:
        audio = audio * (10 ** (-20.0 / 20.0) / rms)

    peak = np.max(np.abs(audio))
    if peak > 0.95:
        audio *= 0.95 / peak

    sf.write(wav_path, audio, sr, subtype="PCM_16")
    if job_id:
        log(job_id, "Prétraitement audio terminé.", "success")


# ---------------------------------------------------------------------------
# Diarisation
# ---------------------------------------------------------------------------

_diarization_pipeline = None
DIARIZATION_REVISION = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"
VOICE_VECTOR_MODEL = f"community-1:{DIARIZATION_REVISION}:centroid"
MIN_PROFILE_SPEECH = 5  # secondes de voix seule


def _get_diarization_pipeline():
    global _diarization_pipeline
    if _diarization_pipeline is not None:
        return _diarization_pipeline

    import torch

    # LEX-IA fournit le WAV sous forme de tenseur, sans le decodeur TorchCodec.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"\s*torchcodec is not installed correctly.*")
        from pyannote.audio import Pipeline
        from pyannote.audio.telemetry.metrics import set_telemetry_metrics

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN manquant. Acceptez les conditions de Community-1 sur Hugging Face.")
    set_telemetry_metrics(False)
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1", token=hf_token,
        revision=DIARIZATION_REVISION,
    )
    if pipeline is None:
        raise RuntimeError("Impossible de charger Community-1. Vérifiez l'accès au modèle.")
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
    _diarization_pipeline = pipeline
    return pipeline


def _speaker_turns(annotation) -> list[dict]:
    return [
        {"start": turn.start, "end": turn.end, "speaker": speaker}
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]


def _usable_speaker_vectors(raw, overlaps, embeddings) -> dict:
    labels = raw.labels()
    if embeddings is None or len(embeddings) != len(labels):
        return {}
    vectors = {}
    for speaker, vector in zip(labels, embeddings):
        timeline = raw.label_timeline(speaker).support()
        solo_seconds = timeline.duration() - timeline.crop(overlaps).duration()
        norm = np.linalg.norm(vector)
        if solo_seconds >= MIN_PROFILE_SPEECH and np.isfinite(norm) and norm > 0:
            vectors[speaker] = (vector / norm).round(6).tolist()
    return vectors


def diarize_audio(wav_path: str, job_id: str, speaker_options: dict) -> dict[str, list[dict]]:
    import torch

    log(job_id, "Diarisation : identification des locuteurs avec Community-1.", "step")
    pipeline = _get_diarization_pipeline()
    frames, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
    output = pipeline(
        {"waveform": torch.from_numpy(frames.T), "sample_rate": sample_rate}, **speaker_options,
    )
    raw = output.speaker_diarization
    overlaps = raw.get_overlap()
    _speaker_vectors[job_id] = _usable_speaker_vectors(raw, overlaps, output.speaker_embeddings)
    count = len(raw.labels())
    log(job_id, f"Diarisation terminée : {count} locuteur(s) identifié(s).", "success")
    return {
        "diarization_turns": _speaker_turns(output.exclusive_speaker_diarization),
        "diarization_raw_turns": _speaker_turns(raw),
        "diarization_overlaps": [{"start": turn.start, "end": turn.end} for turn in overlaps],
    }


def _build_speaker_meta(segments: list, diar_segments: list, overlaps: list) -> list[dict]:
    turns_by_speaker = {}
    for turn in diar_segments:
        turns_by_speaker.setdefault(turn["speaker"], []).append(turn)
    if overlaps and diar_segments:
        from pyannote.core import Segment, Timeline

        extent = Segment(min(turn["start"] for turn in diar_segments), max(turn["end"] for turn in diar_segments))
        solo = Timeline(Segment(turn["start"], turn["end"]) for turn in overlaps).gaps(support=extent)
    meta = []
    for i, (speaker_id, speaker_diar) in enumerate(turns_by_speaker.items(), 1):
        # Preferer un passage ou la personne parle seule.
        longest = max(speaker_diar, key=lambda d: d["end"] - d["start"])
        clip_start = longest["start"]
        clip_end = longest["end"]
        if overlaps:
            timeline = Timeline(Segment(turn["start"], turn["end"]) for turn in speaker_diar)
            clean = max(timeline.crop(solo), key=lambda turn: turn.duration, default=None)
            if clean and clean.duration >= min(2, clip_end - clip_start):
                clip_start, clip_end = clean.start, clean.end
        clip_end = min(clip_end, clip_start + 8.0)

        excerpt = next((
            seg["text"] for seg in segments if seg["speaker_id"] == speaker_id
            and seg["start"] < clip_end and seg["end"] > clip_start
        ), "")

        meta.append({
            "id":         speaker_id,
            "label":      f"Locuteur {i}",
            "clip_start": clip_start,
            "clip_end":   clip_end,
            "excerpt":    excerpt,
            "speech_secs": round(sum(d["end"] - d["start"] for d in speaker_diar), 1),
        })
    return meta


NEAREST_TURN_SECS = 2.0  # un mot transcrit entre deux tours garde la voix la plus proche
MIN_RUN_WORDS = 3       # en dessous, un changement de voix au milieu d'une phrase est traite comme du bruit
MAX_PAUSE_SECS = 1.5
MAX_SEGMENT_SECS = 30.0
SENTENCE_END = (".", "?", "!", "\N{HORIZONTAL ELLIPSIS}")
# Seuls dans une phrase, ces acquiescements et hesitations n'apportent rien a la lecture.
FILLER_WORDS = frozenset({
    "ah", "bah", "ben", "bon", "d'accord", "euh", "hein", "heu", "hm", "hmm", "hum",
    "mh", "mhm", "mm", "mmh", "oh", "ok", "okay", "ouais", "oui", "super", "voilà",
})


def _speaker_lookup(diar_segments):
    turns = sorted(diar_segments, key=lambda turn: turn["start"])
    speaker_ids = dict.fromkeys(turn["speaker"] for turn in diar_segments)
    labels = {speaker: f"Locuteur {i}" for i, speaker in enumerate(speaker_ids, 1)}
    first_turn = 0

    def nearest(start, end):
        gap, speaker = min(((max(turn["start"] - end, start - turn["end"]), turn["speaker"]) for turn in turns),
                           default=(math.inf, None))
        return speaker if gap <= NEAREST_TURN_SECS else None

    def lookup(start, end):
        nonlocal first_turn
        while first_turn < len(turns) and turns[first_turn]["end"] <= start:
            first_turn += 1
        overlaps = {}
        for index in range(first_turn, len(turns)):
            turn = turns[index]
            if turn["start"] >= end:
                break
            overlap = min(end, turn["end"]) - max(start, turn["start"])
            if overlap > 0:
                speaker = turn["speaker"]
                overlaps[speaker] = overlaps.get(speaker, 0.0) + overlap
        speaker = max(overlaps, key=overlaps.get) if overlaps else nearest(start, end)
        return {"speaker_id": speaker, "speaker": labels.get(speaker, "Inconnu")}

    return lookup


def _is_filler(sentence) -> bool:
    text = "".join(word.word for word in sentence).lower().replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")
    return all(token in FILLER_WORDS for token in re.findall(r"[\w']+", text))


def _sentences(words) -> list:
    """Regroupe les mots horodates en phrases (ponctuation et pauses), sans les acquiescements hors reponse."""
    sentences, sentence = [], []
    for word in words:
        if sentence and word.start - sentence[-1].end > MAX_PAUSE_SECS:
            sentences.append(sentence)
            sentence = []
        sentence.append(word)
        if word.word.strip().endswith(SENTENCE_END):
            sentences.append(sentence)
            sentence = []
    if sentence:
        sentences.append(sentence)
    # Un "Oui." qui suit une question est une reponse : il reste au compte rendu.
    return [sentence for index, sentence in enumerate(sentences)
            if not _is_filler(sentence) or (index and sentences[index - 1][-1].word.strip().endswith("?"))]


def _coalesce(runs):
    merged = []
    for assignment, words in runs:
        if merged and merged[-1][0]["speaker_id"] == assignment["speaker_id"]:
            merged[-1] = (merged[-1][0], merged[-1][1] + words)
        else:
            merged.append((assignment, words))
    return merged


def _sentence_runs(sentence, lookup):
    """Decoupe une phrase par voix en absorbant les courtes bascules dues au bruit d'attribution."""
    runs = _coalesce([(lookup(word.start, word.end), [word]) for word in sentence])
    while len(runs) > 1:
        index = min(range(len(runs)), key=lambda i: len(runs[i][1]))
        if len(runs[index][1]) >= MIN_RUN_WORDS:
            break
        # Une voix inconnue ou une bascule breve rejoint le voisin le plus long.
        neighbors = [i for i in (index - 1, index + 1) if 0 <= i < len(runs)]
        target = max(neighbors, key=lambda i: (runs[i][0]["speaker_id"] is not None, len(runs[i][1])))
        runs[index] = (runs[target][0], runs[index][1])
        runs = _coalesce(runs)

    # Le modele met une majuscule en debut de prise de parole, meme sans ponctuation. Une bascule de voix
    # sur un mot en minuscule coupe une phrase qui continue : le groupe prend sa voix majoritaire.
    groups = []
    for run in runs:
        if groups and not run[1][0].word.strip()[:1].isupper():
            groups[-1].append(run)
        else:
            groups.append([run])
    result = []
    for group in groups:
        totals = {}
        for assignment, words in group:
            totals[assignment["speaker_id"]] = totals.get(assignment["speaker_id"], 0) + len(words)
        best = max(group, key=lambda run: totals[run[0]["speaker_id"]])[0]
        result.append((best, [word for _, words in group for word in words]))
    return _coalesce(result)


def _build_segments(words: list, diar_segments: list | None = None) -> list[dict]:
    """Construit les passages horodates : une phrase par passage sans voix, des prises de parole sinon."""
    if diar_segments is None:
        return [
            {"start": round(sentence[0].start, 3), "end": round(sentence[-1].end, 3),
             "text": "".join(word.word for word in sentence).strip(), "speaker": None}
            for sentence in _sentences(words)
        ]

    lookup = _speaker_lookup(diar_segments)
    result = []
    for sentence in _sentences(words):
        for assignment, words in _sentence_runs(sentence, lookup):
            text = "".join(word.word for word in words)
            last = result[-1] if result else None
            # Les phrases successives d'une meme voix forment un passage, sans devenir trop longs.
            if (last and last["speaker_id"] == assignment["speaker_id"]
                    and words[0].start - last["end"] <= MAX_PAUSE_SECS
                    and words[-1].end - last["start"] <= MAX_SEGMENT_SECS):
                last["end"] = round(words[-1].end, 3)
                last["text"] += text
            else:
                result.append({"start": round(words[0].start, 3), "end": round(words[-1].end, 3),
                               "text": text, **assignment})
    for segment in result:
        segment["text"] = segment["text"].strip()
    return result


MIN_OVERLAP_SECS = 1.0  # en dessous, deux voix qui se chevauchent ne sont pas signalees


def _clock(value: float) -> str:
    hours, rest = divmod(int(value), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def _diarized_transcript(segments, overlaps=()):
    """
    Compte rendu facon greffier : "LOCUTEUR 1 (01:20) : texte", un paragraphe par prise de parole.
    Une prise de parole coupee en cours de phrase finit par "...", et un chevauchement de voix
    d'au moins une seconde est signale apres le passage pendant lequel il commence.
    """
    simultaneous = set()
    for overlap in overlaps:
        if overlap["end"] - overlap["start"] >= MIN_OVERLAP_SECS:
            started = [index for index, seg in enumerate(segments) if seg["start"] <= overlap["start"]]
            simultaneous.add(started[-1] if started else 0)

    paragraphs = []
    for index, seg in enumerate(segments):
        if not paragraphs or paragraphs[-1][0][0]["speaker"] != seg["speaker"]:
            paragraphs.append([])
        paragraphs[-1].append((seg, index in simultaneous))

    rendered = []
    for paragraph in paragraphs:
        parts = []
        for position, (seg, overlapped) in enumerate(paragraph):
            text = seg["text"]
            if position == len(paragraph) - 1 and not text.endswith(SENTENCE_END):
                text = text.rstrip(",;: ") + "..."
            parts.append(text + (" (propos simultanés)" if overlapped else ""))
        first = paragraph[0][0]
        rendered.append(f"{first['speaker'].upper()} ({_clock(first['start'])}) : {' '.join(parts)}")
    return "\n\n".join(rendered)


def _save_speaker_clips(job_id: str, speaker_meta: list, wav_path: str) -> None:
    """Extrait un court extrait MP3 par locuteur depuis wav_path."""
    clips: dict = {}
    for speaker in speaker_meta:
        duration = speaker["clip_end"] - speaker["clip_start"]
        if duration <= 0:
            continue
        mp3_path = os.path.join(
            _job_directory(job_id),
            f"lexia_{job_id}_spk_{speaker['id']}.mp3",
        )
        try:
            subprocess.run(
                [FFMPEG_BIN, "-y",
                 "-ss", str(speaker["clip_start"]),
                 "-t",  str(duration),
                 "-i",  wav_path,
                 "-b:a", "64k", mp3_path],
                capture_output=True, check=True, timeout=30,
            )
            clips[speaker["id"]] = mp3_path
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            app.logger.warning("Extrait de locuteur indisponible pour le job %s", job_id)
    _speaker_clips[job_id] = clips


# ---------------------------------------------------------------------------
# Echantillons de voix
# ---------------------------------------------------------------------------

VOICE_FILE = "voice.flac"
WORDS_FILE = "words.json"
VOICE_CLIP_SECS = (2.0, 15.0)  # longueurs acceptees par les outils courants de clonage de voix
VOICE_GAP_SECS = 0.5    # une pause plus longue ouvre un nouvel extrait
VOICE_MARGIN_SECS = 0.2  # distance minimale avec toute autre voix, chevauchements compris
VOICE_PAD_SECS = 0.1     # marge autour des mots, plus courte que VOICE_MARGIN_SECS
VOICE_REFERENCE_SECS = 10.0  # duree visee pour l'extrait de reference


def _voice_samples_ready(directory: Path) -> bool:
    return (directory / VOICE_FILE).is_file() and (directory / WORDS_FILE).is_file()


def _voice_clips(words, turns, raw_turns, speaker_ids) -> list[tuple[float, float, str]]:
    """Phrases d'une voix sans autre voix autour : des paires audio et texte exactes pour le clonage."""
    lookup = _speaker_lookup(turns)
    others = [(turn["start"] - VOICE_MARGIN_SECS, turn["end"] + VOICE_MARGIN_SECS)
              for turn in raw_turns if turn["speaker"] not in speaker_ids]
    clips, current = [], []

    def close():
        if current and current[-1].end - current[0].start >= VOICE_CLIP_SECS[0]:
            clips.append((current[0].start, current[-1].end, "".join(word.word for word in current).strip()))
        current.clear()

    for word in words:
        own = lookup(word.start, word.end)["speaker_id"] in speaker_ids
        if not own or any(start < word.end and end > word.start for start, end in others):
            close()
            continue
        if current and (word.start - current[-1].end > VOICE_GAP_SECS
                        or word.end - current[0].start > VOICE_CLIP_SECS[1]):
            close()
        current.append(word)
        if word.word.strip().endswith(SENTENCE_END) and word.end - current[0].start >= VOICE_CLIP_SECS[0]:
            close()
    close()
    return clips


def _write_voice_samples(archive_file, directory: Path, clips: list, folder: str, title: str | None) -> None:
    """Archive LJSpeech : wavs/, metadata.csv (id|texte|texte), un extrait de reference et un mode d'emploi."""
    with sf.SoundFile(directory / VOICE_FILE) as audio, zipfile.ZipFile(archive_file, "w") as archive:
        rate = audio.samplerate

        def add_wav(name, start, end):
            first = max(0, int((start - VOICE_PAD_SECS) * rate))
            audio.seek(first)
            buffer = io.BytesIO()
            sf.write(buffer, audio.read(int((end + VOICE_PAD_SECS) * rate) - first, dtype="int16"),
                     rate, format="WAV", subtype="PCM_16")
            archive.writestr(f"{folder}/{name}", buffer.getvalue())

        lines = []
        for index, (start, end, text) in enumerate(clips, 1):
            clip_id = f"{folder}_{index:04d}"
            add_wav(f"wavs/{clip_id}.wav", start, end)
            text = text.replace("|", " ")
            lines.append(f"{clip_id}|{text}|{text}")
        archive.writestr(f"{folder}/metadata.csv", "\n".join(lines) + "\n")

        start, end, text = min(clips, key=lambda clip: abs(clip[1] - clip[0] - VOICE_REFERENCE_SECS))
        add_wav("reference.wav", start, end)
        archive.writestr(f"{folder}/reference.txt", text + "\n")
        total = sum(end - start for start, end, _ in clips)
        archive.writestr(f"{folder}/LISEZMOI.txt", (
            f"Échantillons de voix : {folder}\n"
            f"Source : {title or 'enregistrement LEX-IA'}\n"
            f"{len(clips)} extraits, {total / 60:.1f} min de parole seule, WAV mono {rate} Hz 16 bits.\n\n"
            "wavs/ et metadata.csv (identifiant|texte|texte) suivent le format LJSpeech, accepté par la plupart\n"
            "des outils d'entraînement de voix. reference.wav et reference.txt forment un extrait d'environ\n"
            "10 secondes pour les outils qui clonent une voix à partir d'un seul exemple.\n"
            "Le texte est celui de la transcription : relisez-le avant un entraînement.\n"
            "À n'utiliser qu'avec l'accord de la personne enregistrée.\n"
        ))


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------

def _window_bounds(audio) -> list[int]:
    """Bornes de fenetres d'environ 5 minutes, coupees au passage de 0,5 s le plus calme."""
    frame, step = SAMPLE_RATE // 2, SAMPLE_RATE // 10
    window, search = ASR_WINDOW_SECS * SAMPLE_RATE, ASR_CUT_SEARCH_SECS * SAMPLE_RATE
    bounds, target = [0], window
    while target < len(audio) - search:
        quietest = min(range(target - search, target + search - frame, step),
                       key=lambda start: float(np.mean(audio[start:start + frame] ** 2)))
        bounds.append(quietest + frame // 2)
        target = bounds[-1] + window
    bounds.append(len(audio))
    return bounds


def _timed_words(aligned: dict, start: float, end: float) -> list:
    """
    Mots horodates d'une fenetre. L'alignement omet la ponctuation isolee (" ?" en francais)
    et les mots qu'il ne sait pas placer : ils sont rattaches au mot precedent pour garder tout le texte.
    """
    chunks = iter(aligned["chunks"])
    chunk = next(chunks, None)
    words, pending = [], ""
    for token in aligned["text"].split():
        if chunk is not None and chunk["text"] == token:
            words.append(SimpleNamespace(start=start + chunk["timestamp"][0], end=start + chunk["timestamp"][1],
                                         word=pending + " " + token))
            pending = ""
            chunk = next(chunks, None)
        elif words:
            words[-1].word += " " + token
        else:
            pending += " " + token
    if pending:
        words.append(SimpleNamespace(start=start, end=end, word=pending))
    return words


# Une phrase francaise ne s'acheve pas sur ces mots : un point apres eux marque une phrase interrompue.
# Les mots qui peuvent finir une phrase ("avec", "si", "qui", "aussi", "nous") n'y figurent pas.
INTERRUPTED_LAST_WORDS = frozenset({
    "le", "la", "les", "l'", "un", "une", "des", "du", "de", "d'", "au", "aux", "à", "par", "sur", "sous",
    "dans", "en", "vers", "chez", "entre", "et", "ou", "mais", "donc", "car", "que", "qu'", "parce",
    "puisque", "lorsque", "comme", "je", "j'", "tu", "il", "elle", "on", "ils", "elles", "me", "te", "se",
    "ce", "c'est", "cette", "cet", "ces", "mon", "ma", "mes", "ton", "ta", "tes", "son", "sa", "ses",
    "notre", "nos", "votre", "vos", "leurs",
})

_NOUN_DETERMINERS = frozenset({
    "le", "la", "les", "l'", "un", "une", "des", "du", "au", "aux", "ce", "cet", "cette", "ces", "mon", "ma",
    "mes", "ton", "ta", "tes", "son", "sa", "ses", "notre", "nos", "votre", "vos", "leur", "leurs", "quel",
    "quelle", "quels", "quelles",
})
_PREPOSITIONS = frozenset({
    "à", "de", "d'", "avec", "pour", "sans", "chez", "sur", "sous", "contre", "vers", "entre", "par", "comme",
    "après", "avant", "derrière", "devant", "envers", "malgré", "selon", "sauf",
})
# Certains de ces mots finissent pourtant une phrase selon le mot qui les precede ("" : debut de phrase) :
# "avec elle.", "c'est elle.", "coupe le son.", "pas de sous.", "les leurs.", "il entre.", "dis donc.".
COMPLETE_AFTER = {
    "elle": _PREPOSITIONS | {"", "est", "c'est", "était", "c'était"},
    "elles": _PREPOSITIONS | {"", "sont", "étaient"},
    "son": _NOUN_DETERMINERS, "ton": _NOUN_DETERMINERS, "leurs": _NOUN_DETERMINERS,
    "car": _NOUN_DETERMINERS, "vers": _NOUN_DETERMINERS,
    "sous": _NOUN_DETERMINERS | {"de", "d'"},
    "entre": frozenset({"", "je", "il", "elle", "on", "qui", "ça"}),
    "donc": frozenset({"dis", "dites", "allez", "allons", "viens", "venez", "tiens", "tenez", "voyons",
                       "regarde", "regardez", "écoute", "écoutez", "attends", "attendez"}),
}

# Mots frequents propres a chaque langue, pour reconnaitre un enregistrement francais en mode automatique.
FRENCH_MARKERS = frozenset({
    "le", "la", "les", "des", "du", "et", "est", "je", "il", "elle", "pas", "une", "que", "qui", "c'est",
    "pour", "dans", "avec", "mais", "ce", "nous", "vous", "ça", "oui", "très", "sur",
})
ENGLISH_MARKERS = frozenset({
    "the", "and", "is", "you", "i", "it", "that", "to", "of", "what", "this", "not", "are", "was", "yes",
    "with", "for", "have", "we", "they", "but", "my", "your", "do",
})


def _normalized(token: str) -> str:
    return token.lower().replace("\N{RIGHT SINGLE QUOTATION MARK}", "'").strip(",;:.?!\N{HORIZONTAL ELLIPSIS}")


def _looks_french(words) -> bool:
    tokens = [_normalized(token) for word in words for token in word.word.split()]
    return sum(token in FRENCH_MARKERS for token in tokens) > sum(token in ENGLISH_MARKERS for token in tokens)


def _mark_interruptions(words) -> None:
    """Remplace par "..." le point pose apres un mot qui ne peut pas finir une phrase en francais."""
    before = ""
    for word in words:
        tokens = word.word.split()
        if not tokens:
            continue
        if len(tokens) > 1:
            before = tokens[-2]
        text = word.word.rstrip()
        if text.endswith(".") and not text.endswith(".."):
            last = tokens[-1][:-1]
            normalized = _normalized(last)
            previous = "" if before.endswith(SENTENCE_END) else _normalized(before)
            # Un sigle en capitales ("le LA.") n'est pas un article.
            if (not last.isupper() and normalized in INTERRUPTED_LAST_WORDS
                    and previous not in COMPLETE_AFTER.get(normalized, ())):
                word.word = text[:-1] + "..."
        before = tokens[-1]


def _transcribe_words(wav_path: str, language: str, job_id: str | None = None) -> list:
    """Transcrit en mode clean et renvoie les mots avec leur debut et leur fin en secondes."""
    import torch

    processor, model = _asr_model()
    audio, _ = sf.read(wav_path, dtype="float32")
    code = None if language == "auto" else language
    bounds = _window_bounds(audio)
    words = []
    for start, end in zip(bounds, bounds[1:]):
        inputs = processor.apply_transcription_request(
            audio[start:end], language=code, transcript_mode="clean",
        ).to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            outputs = model.generate(**inputs, return_alignment_logits=True)
        texts = processor.decode(outputs.sequences, skip_special_tokens=True,
                                 audio_chunk_index=inputs["audio_chunk_index"])
        aligned = processor.align_word_timestamps(texts, outputs.alignment_logits, inputs["attention_mask"],
                                                  language=code, audio_chunk_index=inputs["audio_chunk_index"])[0]
        if aligned["alignment_error"]:
            app.logger.warning("Horodatage approximatif : %s", aligned["alignment_error"])
        words += _timed_words(aligned, start / SAMPLE_RATE, end / SAMPLE_RATE)
        if job_id:
            jobs[job_id]["processed_secs"] = end / SAMPLE_RATE
    if language == "fr" or (language == "auto" and _looks_french(words)):
        _mark_interruptions(words)
    return words


def _transcribe_and_diarize(wav_path, raw_wav, language, diarize, speaker_options, job_id):
    jobs[job_id]["status"] = "transcribing"
    words = _transcribe_words(wav_path, language, job_id)
    # Le modele ne renvoie pas la langue detectee.
    detected_lang = None if language == "auto" else language
    diarization = None
    if diarize:
        jobs[job_id]["status"] = "diarizing"
        try:
            diarization = diarize_audio(raw_wav, job_id, speaker_options)
        except Exception:
            app.logger.exception("Détection des voix indisponible pour le job %s", job_id)
            jobs[job_id]["diarization_warning"] = (
                "Le texte est prêt, mais les voix n’ont pas pu être distinguées. "
                "Vérifiez la détection dans les réglages avancés, puis relancez-la depuis le lecteur."
            )
            log(job_id, "La transcription est conservée sans attribution des voix.", "info")

    turns = diarization["diarization_turns"] if diarization is not None else None
    segments = _build_segments(words, turns)
    jobs[job_id]["segments"] = segments
    # Tous les mots horodates, acquiescements compris : page de lecture exportee et echantillons de voix.
    try:
        (_job_directory(job_id) / WORDS_FILE).write_text(json.dumps(
            [[round(word.start, 3), round(word.end, 3), word.word] for word in words], ensure_ascii=False,
        ), encoding="utf-8")
    except OSError:
        app.logger.exception("Mots horodates non sauvegardes pour le job %s", job_id)
    if diarization is None:
        return "\n".join(seg["text"] for seg in segments), detected_lang, ASR_LABEL

    speaker_meta = _build_speaker_meta(segments, turns, diarization["diarization_overlaps"])
    jobs[job_id].update(speakers=speaker_meta, diarized=True,
                        speaker_options=speaker_options, **diarization)
    return (_diarized_transcript(segments, diarization["diarization_overlaps"]),
            detected_lang, ASR_LABEL + " + Diarisation")


def _transcribe_source(job_id, src, tmpdir, language, preprocess, diarize, test_mode, speaker_options,
                       clip_start=0, clip_end=None):
    job = jobs[job_id]
    job["status"] = "preparing"
    raw_wav = os.path.join(tmpdir, "audio.wav")
    limit = clip_end - clip_start if clip_end is not None else test_mode or MAX_AUDIO_SECONDS + 1
    try:
        convert_to_wav(src, raw_wav, limit, start=clip_start)
    except subprocess.CalledProcessError:
        _fail_job(job_id, "Format audio non reconnu par FFmpeg.")
        return
    duration = sf.info(raw_wav).duration
    if not 0 < duration <= MAX_AUDIO_SECONDS:
        message = "Aucun audio dans cet extrait. Vérifiez ses repères de temps." if not duration and (
            clip_start or clip_end is not None
        ) else "L'audio est vide ou dépasse la durée maximale de 4 heures."
        _fail_job(job_id, message)
        return
    job.update(duration_secs=round(duration, 2), test_mode=test_mode)
    if clip_start or clip_end is not None:
        job["source_range"] = {"start": clip_start, "end": round(clip_start + duration, 3)}
    wav_path = raw_wav
    if preprocess:
        wav_path = os.path.join(tmpdir, "processed.wav")
        shutil.copyfile(raw_wav, wav_path)
        preprocess_audio(wav_path, job_id)
    # Seul audio garde pour le resultat, a la frequence d'origine : ecoute, telechargement, page d'ecoute,
    # relance de la detection des voix et echantillons de voix en sont tires a la demande.
    voice_file = _job_directory(job_id) / VOICE_FILE
    try:
        convert_to_wav(src, voice_file, limit, start=clip_start, sample_rate=None)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        app.logger.warning("Audio d'origine non conserve pour le job %s", job_id)
        log(job_id, "L’audio ne pourra pas être réécouté ni téléchargé.", "info")

    job["status"] = "waiting_gpu"
    with gpu_lock:
        transcript, detected_lang, model_used = _transcribe_and_diarize(
            wav_path, raw_wav, language, diarize, speaker_options, job_id
        )
    job["voice_samples_available"] = _voice_samples_ready(_job_directory(job_id)) and job["diarized"]
    if job["speakers"]:
        _save_speaker_clips(job_id, job["speakers"], raw_wav)
    job["audio_available"] = voice_file.is_file()
    job["rediarize_available"] = job["audio_available"] and bool(job["segments"])
    _finish_job(job_id, transcript, detected_lang, model_used)


def run_transcription_from_file(job_id, file_path, options) -> None:
    with tempfile.TemporaryDirectory(dir=_job_directory(job_id)) as tmpdir:
        try:
            _transcribe_source(job_id, file_path, tmpdir, **options)
        finally:
            file_path.unlink(missing_ok=True)


def run_transcription(job_id, url, options) -> None:
    jobs[job_id]["status"] = "downloading"
    log(job_id, "Téléchargement de la piste audio.", "step")
    with tempfile.TemporaryDirectory(dir=_job_directory(job_id)) as tmpdir:
        try:
            result = subprocess.run(
                YTDLP_BIN + [
                    "-f", "ba/b", "--max-filesize", "512M", "--no-simulate",
                    "--print", "before_dl:LEXIA_TITLE %(title)s",
                    "--print", "after_move:LEXIA_FILE %(filepath)s",
                    "-o", os.path.join(tmpdir, "source.%(ext)s"), "--", url,
                ],
                env=YTDLP_ENV, encoding="utf-8", errors="replace", capture_output=True,
                check=True, timeout=DOWNLOAD_TIMEOUT,
            )
        except subprocess.CalledProcessError as exc:
            _fail_job(job_id, SITE_BLOCKED if _site_blocks(exc.stderr)
                      else "Impossible de télécharger l'audio depuis cette URL.")
            return
        source = None
        for line in result.stdout.splitlines():
            if line.startswith("LEXIA_TITLE "):
                jobs[job_id]["title"] = line.removeprefix("LEXIA_TITLE ")[:200]
            elif line.startswith("LEXIA_FILE "):
                source = Path(line.removeprefix("LEXIA_FILE ")).resolve()
        if (source is None or source.parent != Path(tmpdir).resolve()
                or not source.is_file() or source.stat().st_size > app.config["MAX_CONTENT_LENGTH"]):
            _fail_job(job_id, "Aucun audio téléchargé ou limite de taille dépassée.")
            return
        _transcribe_source(job_id, source, tmpdir, **options)


def run_rediarization(job_id, source, original_segments, speaker_options):
    job = jobs[job_id]
    try:
        job["status"] = "waiting_gpu"
        with gpu_lock:
            job["status"] = "diarizing"
            try:
                diarization = diarize_audio(source, job_id, speaker_options)
            except Exception:
                app.logger.exception("Détection des voix indisponible pour le job %s", job_id)
                _fail_job(job_id, "La détection des voix a échoué. Vérifiez-la dans les réglages avancés de la page principale.")
                return
        turns = diarization["diarization_turns"]
        lookup = _speaker_lookup(turns)
        segments = [{**seg, **lookup(seg["start"], seg["end"])} for seg in original_segments]
        speakers = _build_speaker_meta(segments, turns, diarization["diarization_overlaps"])
        _save_speaker_clips(job_id, speakers, source)
        transcript = _diarized_transcript(segments, diarization["diarization_overlaps"])
        job.update(segments=segments, speakers=speakers, diarized=True, transcript=transcript, status="done",
                   voice_samples_available=_voice_samples_ready(_job_directory(job["source_job_id"])),
                   **diarization)
    finally:
        source.unlink(missing_ok=True)


def run_voice_review(job_id, source, analysis, confirmed):
    from voice_review import review_voices

    job = jobs[job_id]
    try:
        job["status"] = "waiting_gpu"
        with gpu_lock:
            job["status"] = "diarizing"
            result = review_voices(source, analysis, confirmed, _get_diarization_pipeline()._embedding)
        job.update(voice_review=result, status="done")
    finally:
        source.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Telechargement video (sans transcription)
# ---------------------------------------------------------------------------

# Ligne emise par yt-dlp via --progress-template, parsee pour la barre de progression
_PROGRESS_TAG = "LEXIA_PROGRESS"
_PROGRESS_TEMPLATE = (
    f"download:{_PROGRESS_TAG} %(progress.downloaded_bytes)s|%(progress.total_bytes)s"
    "|%(progress.total_bytes_estimate)s|%(progress.speed)s|%(progress.eta)s"
)


def _video_format_args(quality: str) -> list[str]:
    # "res" compte sur le petit cote : un filtre sur la hauteur ne trouverait rien en 240 sur une video verticale.
    height = VIDEO_QUALITIES[quality]
    size = f"res:{height}" if height else "res"
    return ["-f", "bv*+ba/b", "-S", f"{size},vcodec:h264,ext:mp4:m4a", "--merge-output-format", "mp4"]


def _parse_progress(line: str) -> dict | None:
    """Convertit une ligne LEXIA_PROGRESS en {percent, speed, eta} (valeurs NA -> None)."""
    fields = line.split(_PROGRESS_TAG, 1)[1].strip().split("|")
    if len(fields) != 5:
        return None

    def num(value: str) -> float | None:
        try:
            number = float(value)
            return number if math.isfinite(number) and number >= 0 else None
        except ValueError:
            return None

    downloaded, total, estimate, speed, eta = (num(v) for v in fields)
    total = total or estimate
    if downloaded is None or not total:
        return None
    return {
        "percent": round(min(100.0, downloaded / total * 100), 1),
        "speed":   speed,
        "eta":     int(eta) if eta is not None else None,
    }


def _stop_download(proc) -> None:
    import psutil

    if proc.poll() is not None:
        return
    try:
        parent = psutil.Process(proc.pid)
        processes = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        return
    for process in reversed(processes):
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            app.logger.warning("Impossible d'arrêter un processus du téléchargement")


def _fetch_video(job_id: str, url: str, format_args: list[str],
                 failure: str = "Téléchargement vidéo impossible. Vérifiez l'URL, la qualité ou la taille.") -> Path | None:
    """Telecharge la video dans le dossier de la tache ; en cas d'echec, la tache est en erreur et rien n'est rendu."""
    job = jobs[job_id]
    out_dir = _job_directory(job_id)
    cmd = YTDLP_BIN + format_args + [
        "--newline", "--no-colors", "--progress", "--no-simulate", "--max-filesize", "2G",
        "--progress-template", _PROGRESS_TEMPLATE,
        "--print", "before_dl:LEXIA_TITLE %(title)s",
        "--print", "after_move:LEXIA_FILE %(filepath)s",
        "-o", str(out_dir / "video.%(ext)s"), "--", url,
    ]
    video_path = None
    stream = 0
    with subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        text=True, encoding="utf-8", errors="replace", env=YTDLP_ENV,
    ) as proc:
        deadline = threading.Timer(DOWNLOAD_TIMEOUT, _stop_download, args=(proc,))
        deadline.daemon = True
        deadline.start()
        try:
            for raw in proc.stdout:
                line = raw.strip()
                if line.startswith(_PROGRESS_TAG):
                    progress = _parse_progress(line)
                    if progress:
                        job["progress"] = {**progress, "stream": stream}
                elif line.startswith("LEXIA_TITLE "):
                    job["title"] = line.removeprefix("LEXIA_TITLE ")[:200]
                elif line.startswith("LEXIA_FILE "):
                    video_path = Path(line.removeprefix("LEXIA_FILE ")).resolve()
                elif line.startswith("[download] Destination:"):
                    stream += 1
                elif line.startswith("[Merger]"):
                    job["status"] = "merging"
                elif line.startswith("ERROR:") and _site_blocks(line):
                    failure = SITE_BLOCKED
            proc.wait()
        except Exception:
            _stop_download(proc)
            raise
        finally:
            deadline.cancel()

    if (proc.returncode != 0 or video_path is None
            or video_path.parent != out_dir.resolve() or not video_path.is_file()):
        _fail_job(job_id, failure)
        return None
    if video_path.stat().st_size > 2 * 1024 ** 3:
        _fail_job(job_id, "La vidéo dépasse la taille maximale de 2 Gio.")
        return None
    job["progress"] = {"percent": 100.0, "speed": None, "eta": 0, "stream": stream}
    return video_path


def run_video_download(job_id: str, url: str, quality: str) -> None:
    job = jobs[job_id]
    job["status"] = "downloading"
    if job["audio_only"]:
        log(job_id, "Téléchargement du son seul.", "step")
        video_path = _fetch_video(job_id, url, AUDIO_ONLY_FORMAT,
                                  "Téléchargement du son impossible. Vérifiez l'URL ou la taille.")
    else:
        log(job_id, "Téléchargement des flux vidéo et audio.", "step")
        video_path = _fetch_video(job_id, url, _video_format_args(quality))
    if video_path is None:
        return
    size = video_path.stat().st_size
    _video_files[job_id] = video_path
    log(job_id, "Audio prêt." if job["audio_only"] else "Vidéo prête.", "success")
    job.update(
        status="done", video_available=True, video_ext=video_path.suffix.lstrip("."),
        file_size_mb=round(size / 1024 ** 2, 1),
    )


# Image seule, 720 sur le petit cote : "height<=720" ne garderait que du 360x640 sur une video verticale.
SUBTITLE_VIDEO_FORMAT = ["-f", "bv*/b", "-S", "res:720,vcodec:h264,ext:mp4"]
SUBTITLE_JOIN_SECS = 1.5  # en dessous, deux morceaux de sous-titre se suivent dans une meme phrase
SUBTITLE_LINE_SECS = 10   # sous-titres sans pause ni ponctuation : une ligne horodatee au plus toutes les 10 s


def _subtitle_transcript(cues: list[dict]) -> str:
    """Releve continu : les morceaux proches sont joints en une ligne, precedee de son heure.

    Une ligne s'arrete a une pause, a une fin de phrase ou apres SUBTITLE_LINE_SECS.
    """
    lines, last = [], None
    for cue in cues:
        if (lines and cue["start"] - last["end"] < SUBTITLE_JOIN_SECS
                and not last["text"].endswith((".", "!", "?"))
                and cue["start"] - line_start < SUBTITLE_LINE_SECS):
            lines[-1] += " " + cue["text"]
        else:
            lines.append(f"{_clock(cue['start'])} {cue['text']}")
            line_start = cue["start"]
        last = cue
    return "\n".join(lines)


def _srt_time(seconds: float) -> str:
    millis = round(seconds * 1000)
    return f"{millis // 3_600_000:02d}:{millis // 60_000 % 60:02d}:{millis // 1000 % 60:02d},{millis % 1000:03d}"


def _subtitle_srt(cues: list[dict]) -> str:
    return "".join(f"{index}\n{_srt_time(cue['start'])} --> {_srt_time(cue['end'])}\n{cue['text']}\n\n"
                   for index, cue in enumerate(cues, 1))


def run_subtitles(job_id: str, video_path: Path, options: dict) -> None:
    job = jobs[job_id]
    try:
        job["status"] = "reading"
        log(job_id, "Lecture des sous-titres incrustés.", "step")
        try:
            duration = subtitles.video_duration(video_path)
            start, end = options["clip_start"], options["clip_end"]
            if start and start >= duration:
                _fail_job(job_id, f"Aucune image dans cet extrait : la vidéo dure {duration:.0f} s.")
                return
            # La progression compte depuis le debut de l'extrait.
            job["duration_secs"] = min(duration, end if end is not None else duration) - start
            with gpu_lock:
                cues = subtitles.read_subtitles(
                    video_path, options["zone"], options["clip_start"], options["clip_end"],
                    progress=lambda seconds: job.update(processed_secs=seconds),
                    on_zone=lambda zone, full: job.update(zone_applied=zone, full_subtitles=[
                        {"start": round(cue.start, 2), "end": round(cue.end, 2), "text": cue.text} for cue in full]))
        except subtitles.SubtitleError as exc:
            _fail_job(job_id, str(exc))
            return
        found = [{"start": round(cue.start, 2), "end": round(cue.end, 2), "text": cue.text} for cue in cues]
        log(job_id, f"{len(found)} sous-titres lus." if found else "Aucun sous-titre lu.", "success")
        if "full_subtitles" in job:
            job["full_transcript"] = _subtitle_transcript(job["full_subtitles"])
        job.update(status="done", subtitles=found, transcript=_subtitle_transcript(found),
                   model_used=subtitles.OCR_LABEL)
    finally:
        # La video n'est qu'un intermediaire : le resultat garde seulement le releve.
        try:
            video_path.unlink(missing_ok=True)
        except OSError:
            app.logger.warning("Suppression impossible de la video du job %s", job_id)


def run_subtitles_from_url(job_id: str, url: str, options: dict) -> None:
    jobs[job_id]["status"] = "downloading"
    log(job_id, "Téléchargement de la vidéo, image seule.", "step")
    video_path = _fetch_video(job_id, url, SUBTITLE_VIDEO_FORMAT,
                              "Aucune vidéo lisible à ce lien : audio seul, image ou lien non pris en charge.")
    if video_path is not None:
        run_subtitles(job_id, video_path, options)


# ---------------------------------------------------------------------------
# Routes Flask
# ---------------------------------------------------------------------------

@app.errorhandler(HTTPException)
def http_error(exc):
    return jsonify({"error": exc.description}), exc.code


@app.after_request
def live_cors(response):
    if request.endpoint == "transcribe_live":
        response.headers["Access-Control-Allow-Origin"] = "*"
    if request.endpoint in ("transcribe_live", "status", "get_logs", "download_audio",
                            "download_video_file", "speaker_audio"):
        response.headers["Cache-Control"] = "no-store"
    return response


def _json_object():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("Un objet JSON est attendu.")
    return data


def _read_url(data):
    value = data.get("url")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("URL manquante.")
    value = value.strip()
    try:
        url = urlsplit(value)
        if (len(value) <= 4096 and url.scheme in ("https", "http") and url.hostname
                and url.username is None and not any(ch.isspace() or ord(ch) < 32 for ch in value)):
            _ = url.port
            return value
    except ValueError:
        pass
    raise ValueError("URL HTTP ou HTTPS invalide.")


def _read_bool(data, key, default, form):
    value = data.get(key, default)
    if type(value) is bool:
        return value
    if form and value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise ValueError(f"{key} doit être un booléen.")


def _read_int(data, key, default, form, low, high):
    value = data.get(key, default)
    if form and isinstance(value, str):
        if value == "":
            return default
        if value.isascii() and value.isdecimal() and len(value) <= 6:
            value = int(value)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key} doit être un entier de {low} à {high}.")
    return value


def _read_language(data):
    value = data.get("language", "auto")
    if isinstance(value, str) and value.strip() in SUPPORTED_LANGUAGES:
        return value.strip()
    raise ValueError("Langue non supportée.")


def _read_speaker_options(data, form=False):
    speakers = {}
    for key in ("num_speakers", "min_speakers", "max_speakers"):
        if key in data and data[key] != "":
            speakers[key] = _read_int(data, key, None, form, 1, 20)
    if "num_speakers" in speakers and len(speakers) > 1:
        raise ValueError("Choisissez un nombre exact ou une fourchette de locuteurs.")
    if speakers.get("min_speakers", 1) > speakers.get("max_speakers", 20):
        raise ValueError("Le minimum de locuteurs dépasse le maximum.")
    return speakers


def _read_options(data, form=False):
    diarize = _read_bool(data, "diarize", False, form)
    speakers = _read_speaker_options(data, form)
    if speakers and not diarize:
        raise ValueError("Le nombre de locuteurs nécessite la diarisation.")
    clip_start = _read_int(data, "clip_start", 0, form, 0, MAX_CLIP_POSITION)
    clip_end = _read_int(data, "clip_end", None, form, 1, MAX_CLIP_POSITION) if "clip_end" in data else None
    test_mode = _read_int(data, "test_mode", 0, form, 0, MAX_AUDIO_SECONDS)
    if clip_end is not None and not 0 < clip_end - clip_start <= MAX_AUDIO_SECONDS:
        raise ValueError("La fin doit suivre le début. Un extrait peut durer jusqu’à 4 heures.")
    if test_mode and (clip_start or clip_end is not None):
        raise ValueError("Choisissez un extrait ou un test du début.")
    return {
        "language": _read_language(data),
        # Le debruitage fait perdre a la transcription ponctuation et mots : il reste une option.
        "preprocess": _read_bool(data, "preprocess", False, form),
        "diarize": diarize,
        "test_mode": test_mode,
        "clip_start": clip_start,
        "clip_end": clip_end,
        "speaker_options": speakers,
    }


def _start_job(target, args, *, slots, job=None, upload=None, source_audio=None, source_video=None):
    if not slots.acquire(blocking=False):
        return jsonify({"error": "Trop de traitements en cours. Réessayez dans un instant."}), 429
    job_id = str(uuid.uuid4())
    directory = _job_directory(job_id)
    try:
        directory.mkdir(parents=True)
        if upload is not None:
            source = directory / "input"
            upload.save(source)
            args = (source, *args)
        elif source_audio is not None:
            if not source_audio.is_file():
                raise FileNotFoundError(source_audio)
            # Copie 16 kHz propre au travail : il continue meme si le resultat d'origine expire dans la file.
            source = directory / "source.wav"
            convert_to_wav(source_audio, source, MAX_AUDIO_SECONDS + 1)
            args = (source, *args)
        elif source_video is not None:
            # Lien dur, sinon copie : la lecture continue meme si la tache video expire dans la file.
            source = directory / f"video{source_video.suffix}"
            try:
                os.link(source_video, source)
            except OSError:
                shutil.copy2(source_video, source)
            args = (source, *args)
        _submit_job(job_id, job or _new_job(), target, args, slots)
    except FileNotFoundError:
        slots.release()
        _remove_job_directory(job_id)
        missing = "Vidéo source indisponible ou expirée." if source_video else "Audio source indisponible ou expiré."
        return jsonify({"error": missing}), 404
    except Exception:
        slots.release()
        _remove_job_directory(job_id)
        app.logger.exception("Impossible de préparer le job %s", job_id)
        return jsonify({"error": "Impossible de préparer le traitement."}), 500
    return jsonify({"job_id": job_id})


@app.route("/")
@app.route("/static/index.html")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/clerk.js")
def clerk_script():
    # max_age=0 : le navigateur revalide le script a chaque chargement, une mise a jour s'applique tout de suite.
    return send_from_directory(STATIC_DIR, "clerk.js", max_age=0)


@app.route("/health")
def health():
    with jobs_lock:
        active = sum(1 for job in jobs.values() if job["status"] not in ("done", "error"))
    return jsonify(status="ok", pid=os.getpid(), active_jobs=active + int(live_slot.locked()),
                   ytdlp_version=_installed_ytdlp_version())


@app.route("/languages")
def languages():
    return jsonify(SUPPORTED_LANGUAGES)


@app.route("/transcribe", methods=["POST"])
def transcribe():
    try:
        data = _json_object()
        options = _read_options(data)
        url, video_id = _read_media_source(data)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    if url:
        return _start_job(run_transcription, (url, options), slots=transcription_slots)
    video_job, video_path, refusal = _finished_download(video_id)
    if refusal:
        return refusal
    return _start_job(run_transcription_from_file, (options,), slots=transcription_slots,
                      job=_new_job(video_job["title"]), source_video=video_path)


@app.route("/rediarize/<job_id>", methods=["POST"])
def rediarize(job_id):
    request.max_content_length = 8192
    try:
        speaker_options = _read_speaker_options(_json_object())
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    with jobs_lock:
        source_job = jobs.get(job_id)
        if source_job is None:
            return jsonify({"error": "Job introuvable ou expiré."}), 404
        if source_job["status"] != "done" or not source_job["rediarize_available"]:
            return jsonify({"error": "Un résultat horodaté avec son audio source est nécessaire."}), 409
        segments = source_job["segments"]
        job = _new_job(source_job["title"], kind="rediarization")
        job.update(source_job_id=job_id, speaker_options=speaker_options, duration_secs=source_job["duration_secs"],
                   language=source_job["language"], model_used=source_job["model_used"],
                   source_range=source_job["source_range"])
    return _start_job(run_rediarization, (segments, speaker_options), slots=transcription_slots,
                      job=job, source_audio=_job_directory(job_id) / VOICE_FILE)


@app.route("/review-voices/<job_id>", methods=["POST"])
def start_voice_review(job_id):
    request.max_content_length = 8192
    try:
        data = _json_object()
        analysis_id = data.get("analysis_id", job_id)
        confirmed = data.get("confirmed", [])
        if (not isinstance(analysis_id, str) or len(analysis_id) > 64
                or not isinstance(confirmed, list)
                or any(not isinstance(voice, str) or len(voice) > 100 for voice in confirmed)):
            raise ValueError("Références vocales invalides.")
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    with jobs_lock:
        source_job = jobs.get(job_id)
        analysis = jobs.get(analysis_id)
        if (source_job is None or analysis is None
                or (analysis_id != job_id and analysis.get("source_job_id") != job_id)):
            return jsonify({"error": "Détection des voix introuvable ou expirée."}), 404
        if (source_job["status"] != "done" or not source_job["rediarize_available"]
                or analysis["status"] != "done" or not analysis["diarized"]
                or not analysis["diarization_raw_turns"] or len(analysis["speakers"]) < 2):
            return jsonify({"error": "L’audio source et au moins deux voix détectées sont nécessaires."}), 409
        if not set(confirmed).issubset(speaker["id"] for speaker in analysis["speakers"]):
            return jsonify({"error": "Un extrait confirmé ne correspond plus à cette détection."}), 400
    return _start_job(run_voice_review, (analysis, set(confirmed)), slots=transcription_slots,
                      job=_new_job(kind="voice_review"), source_audio=_job_directory(job_id) / VOICE_FILE)


@app.route("/status/<job_id>")
def status(job_id):
    summary = request.args.get("summary") == "1"
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "Job introuvable ou expiré"}), 404
        snapshot = job.copy()
        logs = snapshot.pop("logs")
        if not summary:
            snapshot["logs"] = list(logs)
        snapshot.pop("log_count")
    if summary:
        for key in ("transcript", "segments", "speakers", "diarization_turns", "diarization_raw_turns",
                    "diarization_overlaps", "voice_review", "subtitles", "full_subtitles",
                    "full_transcript"):
            snapshot.pop(key, None)
    return jsonify(snapshot)


@app.route("/logs/<job_id>")
def get_logs(job_id):
    cursor = request.args.get("since", type=int)
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "Job introuvable ou expiré"}), 404
        logs, count = list(job["logs"]), job["log_count"]
    if cursor is not None:
        logs = logs[max(0, cursor - (count - len(logs))):]
    return jsonify({"logs": logs, "next": count})


@app.route("/test-diarize")
def test_diarize():
    if not gpu_lock.acquire(blocking=False):
        return jsonify({"ok": False, "error": "GPU occupé. Réessayez après le traitement en cours."})
    try:
        _get_diarization_pipeline()
        return jsonify({"ok": True, "message": "Pipeline pyannote chargé."})
    except Exception:
        app.logger.exception("Test pyannote impossible")
        return jsonify({"ok": False, "error": (
            "La détection des voix n’est pas disponible. Vérifiez l’accès à Community-1 "
            "sur Hugging Face et le jeton HF_TOKEN dans le fichier .env."
        )})
    finally:
        gpu_lock.release()


@app.route("/download-audio/<uuid:job_id>")
def download_audio(job_id):
    """Audio du resultat en FLAC, sans perte : le lecteur de la page l'ecoute, le bouton l'enregistre."""
    job_id = str(job_id)
    job = jobs.get(job_id)
    path = _job_directory(job_id) / VOICE_FILE
    if job is None or not job["audio_available"] or not path.is_file():
        return jsonify({"error": "Fichier audio non disponible"}), 404
    safe  = "".join(c if c.isalnum() or c in "- _" else "_" for c in job.get("title") or "audio")
    return send_file(path, as_attachment=True, download_name=f"{safe}.flac", mimetype="audio/flac")


@app.route("/download-video", methods=["POST"])
def download_video():
    try:
        data = _json_object()
        url = _read_url(data)
        quality = data.get("quality", "best")
        if not isinstance(quality, str) or quality not in (*VIDEO_QUALITIES, "audio"):
            raise ValueError("Qualité non supportée.")
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    job = _new_job(kind="video")
    job.update(progress=None, video_available=False, audio_only=quality == "audio")
    return _start_job(run_video_download, (url, quality), slots=video_slots, job=job)


@app.route("/download-video-file/<job_id>")
def download_video_file(job_id):
    path = _video_files.get(job_id)
    if not path or not os.path.isfile(path):
        return jsonify({"error": "Fichier vidéo non disponible"}), 404
    title = (jobs.get(job_id) or {}).get("title") or "video"
    safe  = "".join(c if c.isalnum() or c in "- _" else "_" for c in title)
    ext   = os.path.splitext(path)[1] or ".mp4"
    return send_file(path, as_attachment=True, download_name=f"{safe}{ext}")


def _read_job_id(value) -> str:
    try:
        return str(uuid.UUID(value))
    except (TypeError, ValueError, AttributeError):
        raise ValueError("video_job_id invalide.") from None


def _read_media_source(data) -> tuple[str | None, str | None]:
    """Rend (url, None) ou (None, identifiant d'un telechargement) : l'un ou l'autre, jamais les deux."""
    if "video_job_id" not in data:
        return _read_url(data), None
    if "url" in data:
        raise ValueError("Donnez soit url, soit video_job_id.")
    return None, _read_job_id(data["video_job_id"])


def _finished_download(video_id: str):
    """Rend (tache, fichier, None) pour un telechargement termine, sinon (None, None, reponse d'erreur)."""
    with jobs_lock:
        video_job = jobs.get(video_id)
        path = _video_files.get(video_id)
    if video_job is not None and (video_job["kind"] != "video" or video_job["status"] != "done"):
        return None, None, (jsonify({"error": "Une vidéo téléchargée et terminée est nécessaire."}), 409)
    if video_job is None or path is None or not path.is_file():
        return None, None, (jsonify({"error": "Vidéo introuvable ou expirée."}), 404)
    return video_job, path, None


def _read_subtitle_options(data) -> dict:
    zone = data.get("zone", "ecran")
    if not isinstance(zone, str) or zone not in subtitles.ZONES:
        raise ValueError("Zone non supportée : ecran, haut, milieu ou bas.")
    clip_start = _read_int(data, "clip_start", 0, False, 0, MAX_CLIP_POSITION)
    clip_end = _read_int(data, "clip_end", None, False, 1, MAX_CLIP_POSITION) if "clip_end" in data else None
    if clip_end is not None and not 0 < clip_end - clip_start <= MAX_AUDIO_SECONDS:
        raise ValueError("La fin doit suivre le début. Un extrait peut durer jusqu’à 4 heures.")
    return {"zone": zone, "clip_start": clip_start, "clip_end": clip_end}


@app.route("/read-subtitles", methods=["POST"])
def read_subtitles():
    request.max_content_length = 8192
    try:
        data = _json_object()
        options = _read_subtitle_options(data)
        url, video_id = _read_media_source(data)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    job = _new_job(kind="subtitles")
    if url:
        return _start_job(run_subtitles_from_url, (url, options), slots=transcription_slots, job=job)
    video_job, video_path, refusal = _finished_download(video_id)
    if refusal:
        return refusal
    if video_job.get("audio_only"):
        return jsonify({"error": "Ce téléchargement ne contient que le son : aucun sous-titre à lire."}), 409
    job["title"] = video_job["title"]
    return _start_job(run_subtitles, (options,), slots=transcription_slots, job=job, source_video=video_path)


@app.route("/subtitles/<uuid:job_id>.<fmt>")
def subtitle_file(job_id, fmt):
    job = jobs.get(str(job_id))
    if job is None or job["kind"] != "subtitles" or job["status"] != "done" or fmt not in ("srt", "txt", "json"):
        return jsonify({"error": "Relevé de sous-titres non disponible"}), 404
    cues = job["subtitles"]
    safe = "".join(c if c.isalnum() or c in "- _" else "_" for c in job.get("title") or "sous-titres")
    if fmt == "json":
        body, mimetype = json.dumps(cues, ensure_ascii=False, indent=1), "application/json"
    else:
        body = _subtitle_srt(cues) if fmt == "srt" else _subtitle_transcript(cues)
        mimetype = "application/x-subrip" if fmt == "srt" else "text/plain"
    return send_file(io.BytesIO(body.encode("utf-8")), as_attachment=True, download_name=f"{safe}.{fmt}",
                     mimetype=f"{mimetype}; charset=utf-8")


@app.route("/transcribe-file", methods=["POST"])
def transcribe_file():
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify({"error": "Aucun fichier reçu."}), 400
    try:
        options = _read_options(request.form, form=True)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    title = Path(f.filename.replace("\\", "/")).stem[:200]
    return _start_job(
        run_transcription_from_file, (options,), slots=transcription_slots, job=_new_job(title), upload=f,
    )


@app.route("/speaker-audio/<job_id>/<speaker_id>")
def speaker_audio(job_id, speaker_id):
    clips = _speaker_clips.get(job_id, {})
    path  = clips.get(speaker_id)
    if not path or not os.path.isfile(path):
        return jsonify({"error": "Extrait audio non disponible"}), 404
    return send_file(path, mimetype="audio/mpeg")


@app.route("/voice-signatures/<uuid:job_id>")
def voice_signatures(job_id):
    job_id = str(job_id)
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None or job["status"] != "done" or not job["diarized"]:
            return jsonify(error="Détection des voix indisponible ou expirée."), 404
        vectors = _speaker_vectors.get(job_id, {})
    response = jsonify(model=VOICE_VECTOR_MODEL, voices=vectors)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/voice-samples/<uuid:job_id>")
def voice_samples(job_id):
    """Echantillons d'une voix (ou de plusieurs voix fusionnees) pour le clonage, en archive ZIP."""
    job_id = str(job_id)
    voices = set(request.args.get("voices", "").split(","))
    name = request.args.get("name", "").strip()[:100]
    with jobs_lock:
        analysis = jobs.get(job_id)
        if analysis is None or analysis["status"] != "done" or not analysis["diarized"]:
            return jsonify(error="Détection des voix introuvable ou expirée."), 404
        labels = {speaker["id"]: speaker["label"] for speaker in analysis["speakers"]}
        if not voices <= set(labels):
            return jsonify(error="Cette voix ne correspond plus à la détection affichée."), 400
        directory = _job_directory(analysis.get("source_job_id") or job_id)
        turns = analysis["diarization_turns"]
        raw_turns = analysis["diarization_raw_turns"] or turns
        title = analysis["title"]
    if not _voice_samples_ready(directory):
        return jsonify(error="Échantillons indisponibles : ils sont gardés 24 heures après la transcription."), 404
    try:
        words = [SimpleNamespace(start=start, end=end, word=word)
                 for start, end, word in json.loads((directory / WORDS_FILE).read_text(encoding="utf-8"))]
    except (OSError, ValueError):
        app.logger.exception("Mots horodates illisibles pour le job %s", job_id)
        return jsonify(error="Échantillons indisponibles pour ce résultat."), 500
    clips = _voice_clips(words, turns, raw_turns, voices)
    if not clips:
        return jsonify(error="Aucun passage d’au moins 2 secondes où cette voix parle seule."), 404

    folder = re.sub(r"[^\w-]+", "_", name or labels[min(voices)]).strip("_")[:60] or "voix"
    archive = tempfile.TemporaryFile(dir=JOB_ROOT)
    try:
        _write_voice_samples(archive, directory, clips, folder, title)
    except (OSError, RuntimeError, zipfile.BadZipFile):
        archive.close()
        app.logger.exception("Echantillons de voix impossibles pour le job %s", job_id)
        return jsonify(error="La préparation des échantillons a échoué. Consultez le journal du serveur."), 500
    archive.seek(0)
    response = send_file(archive, mimetype="application/zip", as_attachment=True, download_name=f"voix_{folder}.zip")
    response.headers["Cache-Control"] = "no-store"
    return response


PLAYER_TEMPLATE = Path(__file__).with_name("export") / "player.html"
PLAYER_REQUEST_LIMIT = 16 * 1024 * 1024
PLAYER_MAX_SEGMENTS = 50_000


def _read_player_segments(data) -> list[dict]:
    """Passages corriges envoyes par la page : temps, texte, nom de la voix et chevauchement signale."""
    segments = data.get("segments")
    if not isinstance(segments, list) or not 0 < len(segments) <= PLAYER_MAX_SEGMENTS:
        raise ValueError("Transcription invalide.")
    result = []
    for segment in segments:
        if not isinstance(segment, dict):
            raise ValueError("Transcription invalide.")
        start, end = segment.get("start"), segment.get("end")
        text, speaker = segment.get("text"), segment.get("speaker")
        times_ok = all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                       for value in (start, end)) and 0 <= start <= end
        if (not times_ok or not isinstance(text, str) or len(text) > 20_000
                or not (speaker is None or isinstance(speaker, str) and len(speaker) <= 100)):
            raise ValueError("Transcription invalide.")
        result.append({"start": start, "end": end, "text": text, "speaker": speaker or None,
                       "simultaneous": segment.get("simultaneous") is True})
    return result


def _attach_player_words(directory: Path, segments: list[dict]) -> None:
    """Ajoute les mots horodates aux passages dont le texte n'a pas ete corrige."""
    try:
        saved = json.loads((directory / WORDS_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return
    except (OSError, ValueError):
        app.logger.exception("Mots horodates illisibles dans %s", directory.name)
        return
    # Memes phrases que le texte affiche : les acquiescements retires n'y sont pas.
    kept = [word for sentence in _sentences([SimpleNamespace(start=start, end=end, word=text)
                                             for start, end, text in saved]) for word in sentence]
    index = 0
    for segment in sorted(segments, key=lambda item: item["start"]):
        while index < len(kept) and kept[index].start < segment["start"] - 0.005:
            index += 1
        inside = []
        while index < len(kept) and kept[index].end <= segment["end"] + 0.005:
            inside.append(kept[index])
            index += 1
        if inside and "".join(word.word for word in inside).strip() == segment["text"]:
            segment["words"] = [[word.start, word.end, word.word.strip()] for word in inside]


def _player_audio(directory: Path) -> bytes:
    """
    Audio de la page exportee, tire de voice.flac : AAC mono 32 kbit/s
    en M4A, deux fois plus leger que le MP3 a qualite de voix egale et lu par tous les navigateurs
    (Safari lit mal l'Opus depuis un Blob). Le M4A passe par un fichier : son index s'ecrit a la fin.
    """
    source = directory / VOICE_FILE
    if not source.is_file():
        raise FileNotFoundError(directory)
    with tempfile.TemporaryDirectory(dir=directory) as tmpdir:
        target = Path(tmpdir) / "player.m4a"
        subprocess.run(
            [FFMPEG_BIN, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(source),
             "-map", "0:a:0", "-ac", "1", "-ar", "24000", "-c:a", "aac", "-b:a", "32k",
             "-movflags", "+faststart", str(target)],
            capture_output=True, check=True, timeout=MEDIA_TIMEOUT,
        )
        return target.read_bytes()


def _render_player(title: str, duration, segments: list[dict], audio: bytes) -> str:
    data = json.dumps({"id": str(uuid.uuid4()), "title": title, "duration": duration,
                       "exported": datetime.now().strftime("%d/%m/%Y"), "segments": segments},
                      ensure_ascii=False)
    # Le JSON est place dans une balise script : aucun "<" ne doit pouvoir la refermer.
    values = {"TITLE": html.escape(title), "DATA": data.replace("<", "\\u003c"),
              "AUDIO": base64.b64encode(audio).decode("ascii"),
              "CLERK": (STATIC_DIR / "clerk.js").read_text(encoding="utf-8")}
    # Remplacement en une passe : un texte transcrit ne peut pas injecter un autre champ.
    return re.sub(r"__LEXIA_(TITLE|DATA|AUDIO|CLERK)__", lambda match: values[match.group(1)],
                  PLAYER_TEMPLATE.read_text(encoding="utf-8"))


@app.route("/export-player/<uuid:job_id>", methods=["POST"])
def export_player(job_id):
    """Page HTML autonome : audio inclus, texte qui suit la lecture, corrections et telechargements."""
    request.max_content_length = PLAYER_REQUEST_LIMIT
    job_id = str(job_id)
    try:
        data = _json_object()
        segments = _read_player_segments(data)
        title = data.get("title")
        if title is not None and (not isinstance(title, str) or len(title) > 200):
            raise ValueError("Titre invalide.")
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None or job["status"] != "done" or job["kind"] != "transcription":
            return jsonify(error="Résultat introuvable ou expiré."), 404
        title = (title or job["title"] or "Transcription").strip() or "Transcription"
        duration = job["duration_secs"]
    directory = _job_directory(job_id)
    try:
        audio = _player_audio(directory)
    except FileNotFoundError:
        return jsonify(error="L’audio de ce résultat n’est plus disponible."), 404
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        app.logger.exception("Encodage de la page d'ecoute impossible pour le job %s", job_id)
        return jsonify(error="La préparation de l’audio a échoué. Consultez le journal du serveur."), 500
    _attach_player_words(directory, segments)
    page = _render_player(title, duration, segments, audio)
    safe = re.sub(r"[^\w-]+", "_", title).strip("_")[:80] or "transcription"
    response = send_file(io.BytesIO(page.encode("utf-8")), mimetype="text/html", as_attachment=True,
                         download_name=f"{safe}.html")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/api/transcribe-live", methods=["POST", "OPTIONS"])
def transcribe_live():
    if request.method == "OPTIONS":
        resp = app.make_default_options_response()
        resp.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return resp

    request.max_content_length = LIVE_UPLOAD_LIMIT
    if not live_slot.acquire(blocking=False):
        return jsonify({"error": "Une dictée est déjà en cours."}), 429
    try:
        f = request.files.get("audio")
        if f is None:
            return jsonify({"error": "Champ 'audio' manquant"}), 400
        try:
            language = _read_language(request.form)
            preprocess = _read_bool(request.form, "preprocess", False, form=True)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        JOB_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="lexia_live_", dir=JOB_ROOT) as tmpdir:
            src_path = os.path.join(tmpdir, "input")
            wav_path = os.path.join(tmpdir, "audio.wav")
            f.save(src_path)
            try:
                convert_to_wav(src_path, wav_path, LIVE_MAX_SECONDS + 1)
            except subprocess.CalledProcessError:
                return jsonify({"error": "Format audio non reconnu par FFmpeg."}), 422
            duration = sf.info(wav_path).duration
            if duration <= 0:
                return jsonify({"error": "L'audio est vide."}), 422
            if duration > LIVE_MAX_SECONDS:
                return jsonify({"error": "La dictée est limitée à 120 secondes."}), 413
            if preprocess:
                preprocess_audio(wav_path)

            if not gpu_lock.acquire(blocking=False):
                return jsonify({"error": "GPU occupé. Réessayez dans un instant."}), 503
            try:
                words = _transcribe_words(wav_path, language)
            finally:
                gpu_lock.release()
            transcript = "\n".join(segment["text"] for segment in _build_segments(words))
            return jsonify(transcript=transcript, language=None if language == "auto" else language,
                           duration_secs=round(duration, 2))
    except HTTPException:
        raise
    except subprocess.TimeoutExpired:
        return jsonify({"error": "La conversion audio a dépassé le délai maximal."}), 504
    except Exception:
        app.logger.exception("Erreur pendant la dictée")
        return jsonify({"error": "Erreur interne lors de la transcription."}), 500
    finally:
        live_slot.release()


if __name__ == "__main__":
    from waitress import create_server

    ensure_port_free(SERVER_PORT)
    JOB_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"{_restore_results()} résultat(s) des dernières 24 heures rechargé(s).")
    if not shutil.which(FFMPEG_BIN):
        sys.exit("FFmpeg est introuvable dans le PATH.")
    _update_ytdlp()
    print(f"Chargement de {ASR_LABEL}...")
    _asr_model()
    threading.Thread(target=_cleanup_loop, daemon=True).start()
    server = create_server(app, host="0.0.0.0", port=SERVER_PORT, threads=8,
                           max_request_body_size=app.config["MAX_CONTENT_LENGTH"], connection_limit=50)
    print(f"Serveur LEX-IA prêt sur http://localhost:{SERVER_PORT}", flush=True)
    server.run()
