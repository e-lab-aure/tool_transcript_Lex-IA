# /// script
# requires-python = ">=3.10"
# dependencies = ["mcp==2.4.1"]
# ///
"""Outils LEX-IA pour les agents : transcrire, telecharger une video, lire ses sous-titres incrustes,
comparer ce qui s'affiche et ce qui se dit.

Le serveur d'outils parle a LEX-IA en HTTP sur ce PC et ecrit chaque resultat dans un
dossier de sortie durable ; LEX-IA, lui, ne garde ses resultats que 24 h.
"""

import functools
import json
import mimetypes
import os
import re
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:5000"
WAIT_SECS = 300   # au-dela, l'outil rend la main et l'agent appelle suivre
POLL_SECS = 2
UPLOAD_LIMIT = 512 * 1024 * 1024  # limite des envois de LEX-IA
CHUNK = 1024 * 1024
TASK_MARK = ".tache"  # identifiant de la tache, pour retrouver son dossier a un nouveau suivre
LONG_TASK = "Toujours en cours : appelez suivre avec cette tache."
NO_SUBTITLES = "Aucun sous-titre lu dans cette vidéo."
OVERLAP_SECS = 0.3  # un sous-titre peut s'afficher un peu avant ou apres la parole


class LexiaError(Exception):
    """Erreur a montrer telle quelle a l'agent."""


def _base_url() -> str:
    return os.environ.get("LEXIA_URL", DEFAULT_URL).rstrip("/")


def _open(path: str, data: bytes | None = None, headers: dict | None = None, timeout: float = 60):
    request = urllib.request.Request(_base_url() + path, data=data, headers=headers or {},
                                     method="POST" if data is not None else "GET")
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        try:
            message = json.loads(exc.read()).get("error")
        except (ValueError, AttributeError):
            message = None
        if exc.code == 404 and path.startswith("/status/"):
            raise LexiaError("Tâche introuvable ou expirée sur LEX-IA (gardée 24 h) : relancez l'outil qui l'a créée. "
                             "Les fichiers déjà écrits restent dans le dossier de sortie.") from None
        raise LexiaError(message or f"LEX-IA a répondu {exc.code}.") from None
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        raise LexiaError(f"LEX-IA ne répond pas sur {_base_url()} : lancez tray.bat") from None


def _get_json(path: str) -> dict:
    with _open(path) as response:
        return json.loads(response.read())


def _post_json(path: str, payload: dict) -> str:
    body = json.dumps(payload).encode()
    with _open(path, body, {"Content-Type": "application/json"}) as response:
        return json.loads(response.read())["job_id"]


def _upload_name(file: Path) -> str:
    """Nom d'envoi : le titre du dossier de sortie qui contient le fichier, sinon son propre nom.

    LEX-IA titre un envoi d'apres son nom ; une video telechargee s'appelle video.mp4.
    """
    found = re.match(r"\d{4}-\d{2}-\d{2}_\d{4}_(.+)", file.parent.name)
    return found[1] + file.suffix if found and (file.parent / TASK_MARK).is_file() else file.name


def _post_file(path: str, file: Path, fields: dict) -> str:
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
             for name, value in fields.items()]
    kind = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
    header = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{_upload_name(file)}"\r\n'
              f"Content-Type: {kind}\r\n\r\n").encode()
    body = b"".join(parts) + header + file.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    with _open(path, body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}, timeout=600) as response:
        return json.loads(response.read())["job_id"]


def _task_id(value: str) -> str | None:
    try:
        return str(uuid.UUID(value.strip()))
    except (ValueError, AttributeError):
        return None


def _is_link(value: str) -> bool:
    return value.strip().lower().startswith(("http://", "https://"))


def _clip(debut: int | None, fin: int | None) -> dict:
    clip = {}
    if debut is not None:
        clip["clip_start"] = debut
    if fin is not None:
        clip["clip_end"] = fin
    return clip


def _output_folder(title: str | None, kind: str, job_id: str) -> Path:
    """Dossier propre a ce resultat, directement dans LEXIA_OUTPUT_DIR, au nom nettoye.

    Une tache deja enregistree garde son dossier : appeler suivre de nouveau ne le duplique pas.
    """
    root = Path(os.environ.get("LEXIA_OUTPUT_DIR") or Path.home() / "LEX-IA-sorties")
    for mark in root.glob(f"*/{TASK_MARK}"):
        if mark.read_text(encoding="utf-8").strip() == job_id:
            return mark.parent
    name = unicodedata.normalize("NFC", title or "")
    name = re.sub(r"[^\w-]+", "_", name, flags=re.UNICODE).strip("_")[:60] or kind
    folder = root / f"{datetime.now():%Y-%m-%d_%H%M}_{name}"
    if folder.exists():
        folder = folder.with_name(f"{folder.name}_{job_id[:8]}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / TASK_MARK).write_text(job_id, encoding="utf-8")
    return folder


def _srt_time(seconds: float) -> str:
    millis = round(seconds * 1000)
    return f"{millis // 3_600_000:02d}:{millis // 60_000 % 60:02d}:{millis // 1000 % 60:02d},{millis % 1000:03d}"


def _srt(rows: list[dict]) -> str:
    return "".join(f"{index}\n{_srt_time(row['start'])} --> {_srt_time(row['end'])}\n{row['text']}\n\n"
                   for index, row in enumerate(rows, 1))


def _write(folder: Path, name: str, text: str) -> str:
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def _save_media(job_id: str, folder: Path, name: str) -> str:
    path = folder / name
    with _open(f"/download-video-file/{job_id}", timeout=600) as response, open(path, "wb") as out:
        while chunk := response.read(CHUNK):
            out.write(chunk)
    return str(path)


def _finish(job_id: str, job: dict) -> dict:
    """Ecrit les fichiers du resultat termine et rend ce que l'agent lit."""
    kind = job.get("kind") or "transcription"
    folder = _output_folder(job.get("title"), kind, job_id)
    result = {"tache": job_id, "etat": "done", "titre": job.get("title") or "", "dossier": str(folder)}
    if kind == "video":
        media = "audio" if job.get("audio_only") else "video"
        result[media] = _save_media(job_id, folder, f"{media}.{job.get('video_ext') or 'mp4'}")
        result["fichiers"] = [result[media]]
        result["suite"] = (f"Si la transcription n'a pas déjà été demandée, proposez-la à l'utilisateur (texte et "
                           f"sous-titres .srt) : transcrire avec {job_id}, sans nouveau téléchargement.")
        return result
    if kind == "subtitles":
        rows = job.get("subtitles") or []
        result["fichiers"] = [_write(folder, "releve.txt", job.get("transcript") or ""),
                              _write(folder, "sous-titres.srt", _srt(rows)),
                              _write(folder, "sous-titres.json", json.dumps(rows, ensure_ascii=False, indent=1))]
        result["texte"] = job.get("transcript") or NO_SUBTITLES
        if job.get("zone_applied"):
            whole = [_write(folder, "releve-image-entiere.txt", job.get("full_transcript") or ""),
                     _write(folder, "sous-titres-image-entiere.json",
                            json.dumps(job.get("full_subtitles") or [], ensure_ascii=False, indent=1))]
            result["fichiers"] += whole
            result["zone_appliquee"] = job["zone_applied"]
            result["note"] = (f"Relevé limité à la zone « {job['zone_applied']} », où sont les sous-titres : le texte "
                              f"de décor hors de cette zone est écarté. Celui de l'image entière est dans "
                              f"{Path(whole[0]).name} : lisez-le si un sous-titre semble manquer.")
        return result
    segments = job.get("segments") or []
    named = [{**row, "text": f"{row['speaker']} : {row['text']}" if row.get("speaker") else row["text"]}
             for row in segments]
    result["fichiers"] = [_write(folder, "transcription.txt", job.get("transcript") or ""),
                          _write(folder, "transcription.srt", _srt(named)),
                          _write(folder, "transcription.json", json.dumps(segments, ensure_ascii=False, indent=1))]
    result["texte"] = job.get("transcript") or ""
    return result


def _wait(job_id: str) -> dict:
    deadline = time.monotonic() + WAIT_SECS
    while True:
        state = _get_json(f"/status/{job_id}?summary=1")
        if state["status"] == "error":
            raise LexiaError(state.get("error") or "Le traitement a échoué sur LEX-IA.")
        if state["status"] == "done":
            return _finish(job_id, _get_json(f"/status/{job_id}"))
        if time.monotonic() >= deadline:
            return {"tache": job_id, "etat": state["status"], "message": LONG_TASK}
        time.sleep(POLL_SECS)


def transcrire(source: str, langue: str = "auto", voix: bool = False,
               debut: int | None = None, fin: int | None = None) -> dict:
    """Transcrit l'audio d'un lien (YouTube et tout site lu par yt-dlp), d'un telechargement ou d'un fichier de ce PC.

    source : un lien, l'identifiant de tache rendu par telecharger_video (rien n'est
    retelecharge) ou le chemin d'un fichier audio ou video de ce PC.
    langue : "auto", "fr", "en"... ; voix : separer les personnes qui parlent ;
    debut / fin : extrait en secondes. Ecrit transcription.txt, .srt et .json dans le
    dossier de sortie et rend le texte. Si l'etat n'est pas "done", appelez suivre.
    """
    options = {"language": langue, "diarize": voix, **_clip(debut, fin)}
    task = _task_id(source)
    if task:
        return _wait(_post_json("/transcribe", {"video_job_id": task, **options}))
    if _is_link(source):
        return _wait(_post_json("/transcribe", {"url": source.strip(), **options}))
    file = Path(source).expanduser()
    if not file.is_file():
        raise LexiaError(f"Fichier introuvable : {source}. Donnez un lien ou le chemin d'un fichier audio ou vidéo de ce PC.")
    if file.stat().st_size > UPLOAD_LIMIT:
        raise LexiaError("Fichier trop gros pour LEX-IA (512 Mio au plus) : passez par un lien.")
    fields = {key: str(value).lower() if isinstance(value, bool) else str(value) for key, value in options.items()}
    return _wait(_post_file("/transcribe-file", file, fields))


def telecharger_video(lien: str, qualite: str = "720") -> dict:
    """Telecharge une video, ou seulement son son, dans le dossier de sortie (YouTube et tout site lu par yt-dlp).

    qualite : "best", "1080", "720", "480", "240" (video legere, quand l'image compte peu)
    ou "audio" (son seul : podcast filme, discussion). Rend le chemin du fichier (video ou
    audio) et l'identifiant de tache, a passer a transcrire, ou a lire_sous_titres pour une
    video, sans rien retelecharger. Proposez toujours la transcription a l'utilisateur.
    """
    return _wait(_post_json("/download-video", {"url": lien.strip(), "quality": qualite}))


def lire_sous_titres(source: str, zone: str = "ecran", debut: int | None = None, fin: int | None = None) -> dict:
    """Lit les sous-titres incrustes d'une video (reseaux sociaux, francais ou anglais).

    source : un lien, ou l'identifiant de tache rendu par telecharger_video.
    Pour relire la meme video (autre zone, autre extrait), telechargez-la d'abord.
    zone : "ecran" (image entiere), "haut", "milieu" ou "bas" ; une zone ecarte le texte
    du decor hors de cette partie de l'image, mais aussi un sous-titre place ailleurs.
    debut / fin : extrait en secondes. Rend le releve horodate (un sous-titre affiche sur
    plusieurs images n'y figure qu'une fois) et ecrit releve.txt, sous-titres.srt et
    sous-titres.json. Sur l'image entiere, quand du decor deborde de la bande des
    sous-titres, le releve est limite a leur zone (zone_appliquee) et celui de l'image
    entiere est garde dans releve-image-entiere.txt. Si l'etat n'est pas "done", appelez suivre.
    """
    options = {"zone": zone, **_clip(debut, fin)}
    task = _task_id(source)
    if task:
        return _wait(_post_json("/read-subtitles", {"video_job_id": task, **options}))
    if _is_link(source):
        return _wait(_post_json("/read-subtitles", {"url": source.strip(), **options}))
    raise LexiaError("Donnez un lien ou l'identifiant d'une vidéo téléchargée par LEX-IA.")


def suivre(tache: str) -> dict:
    """Attend la fin d'une tache LEX-IA encore en cours et rend son resultat, comme l'outil qui l'a lancee."""
    task = _task_id(tache)
    if task is None:
        raise LexiaError("Identifiant de tâche invalide.")
    return _wait(task)


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def _compare(cues: list[dict], segments: list[dict]) -> str:
    """Chaque phrase dite, avec les sous-titres affiches pendant qu'elle est dite, puis le texte sans parole.

    Un sous-titre va a la phrase qu'il recouvre le plus, a OVERLAP_SECS pres ; sans phrase, il
    reste seul sur sa ligne.
    """
    shown = [[] for _ in segments]
    alone = []
    for cue in cues:
        overlaps = [min(cue["end"], segment["end"]) - max(cue["start"], segment["start"]) for segment in segments]
        best = max(range(len(segments)), key=overlaps.__getitem__, default=None)
        if best is None or overlaps[best] <= -OVERLAP_SECS:
            alone.append((cue["start"], f"{_clock(cue['start'])} écran seul : {cue['text']}"))
        elif not shown[best] or shown[best][-1] != cue["text"]:
            shown[best].append(cue["text"])
    lines = [(segment["start"], f"{_clock(segment['start'])} voix"
                                f"{' (' + segment['speaker'] + ')' if segment.get('speaker') else ''} : {segment['text']}\n"
                                f"      écran : {' '.join(texts) or '-'}")
             for segment, texts in zip(segments, shown)]
    return "\n".join(line for _, line in sorted(lines + alone, key=lambda item: item[0]))


def _done(task: str, kind: str, label: str) -> tuple[str, dict]:
    job_id = _task_id(task)
    if job_id is None:
        raise LexiaError(f"Identifiant de tâche invalide : {task}")
    job = _get_json(f"/status/{job_id}")
    if (job.get("kind") or "transcription") != kind:
        raise LexiaError(f"La tâche {job_id} n'est pas une {label}.")
    if job["status"] != "done":
        raise LexiaError(f"La tâche {job_id} n'est pas terminée : appelez suivre d'abord.")
    return job_id, job


def comparer(sous_titres: str, transcription: str) -> dict:
    """Aligne dans le temps les sous-titres lus a l'ecran et la transcription de la voix d'une meme video.

    sous_titres : la tache rendue par lire_sous_titres ; transcription : celle rendue par
    transcrire. Rend, pour chaque phrase dite, les sous-titres affiches au meme moment, puis
    le texte affiche sans parole, et l'ecrit dans comparaison.txt, a cote du releve. Servez-
    vous-en pour la synthese : chaque source corrige les erreurs de l'autre.
    """
    screen_id, screen = _done(sous_titres, "subtitles", "lecture de sous-titres")
    _, voice = _done(transcription, "transcription", "transcription")
    text = _compare(screen.get("subtitles") or [], voice.get("segments") or [])
    folder = _output_folder(screen.get("title"), "subtitles", screen_id)
    return {"dossier": str(folder), "fichiers": [_write(folder, "comparaison.txt", text)],
            "texte": text or "Ni parole ni sous-titre dans ces deux tâches."}


def _as_tool(fn, tool_error):
    """Seule une ToolError porte son message jusqu'a l'agent ; les autres erreurs restent generiques."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except LexiaError as exc:
            raise tool_error(str(exc)) from None
    return run


def main() -> None:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError

    server = MCPServer("lexia", instructions=(
        "Outils LEX-IA sur ce PC : transcrire un audio ou une video, telecharger une video, "
        "lire ses sous-titres incrustes, comparer l'ecran et la voix. LEX-IA doit tourner (tray.bat)."))
    for tool in (transcrire, telecharger_video, lire_sous_titres, comparer, suivre):
        server.add_tool(_as_tool(tool, ToolError))
    server.run("stdio")


if __name__ == "__main__":
    main()
