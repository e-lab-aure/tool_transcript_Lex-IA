# LEX-IA - API Reference

LEX-IA is a local speech-to-text server running on a GPU machine. It exposes a
REST API over HTTP. No authentication is required (local/LAN use only).

---

## Base URL

```
http://<HOST>:5000
```

When running locally: `http://localhost:5000`
When accessed from another device on the LAN: `http://<IP_OF_GPU_MACHINE>:5000`

---

## Supported Languages

| Code   | Language              |
|--------|-----------------------|
| `auto` | Auto-detect           |
| `en`   | English               |
| `fr`   | French                |
| `de`   | German                |
| `es`   | Spanish               |
| `it`   | Italian               |
| `pt`   | Portuguese            |
| `nl`   | Dutch                 |
| `pl`   | Polish                |
| `ru`   | Russian               |
| `zh`   | Chinese               |
| `ja`   | Japanese              |
| `ko`   | Korean                |
| `ar`   | Arabic                |

---

## Transcription Models

LEX-IA uses **Cohere Transcribe 2** (`CohereLabs/cohere-transcribe-2.0`, 2B parameters,
Apache 2.0) for every transcription, in its `clean` mode: fillers such as "euh" and
repeated words are left out. It supports the 14 languages listed by `/languages`, times
every word, and does not return the language it detected: `language` is the requested
code, or `null` with `"auto"`.

---

## Endpoints

### 1. `POST /api/transcribe-live` - Live transcription (synchronous)

**This is the primary endpoint for real-time/push-to-talk use cases.**

Accepts a short audio recording, transcribes it immediately, and returns the
text in the HTTP response body. The call blocks until transcription is complete.
No job ID, no polling required.

#### Request

- **Method:** `POST`
- **Content-Type:** `multipart/form-data`
- **CORS:** Enabled (`Access-Control-Allow-Origin: *`)

| Field        | Type    | Required | Default  | Description                                          |
|--------------|---------|----------|----------|------------------------------------------------------|
| `audio`      | file    | yes      | -        | Media file, e.g. WAV, MP3, WebM, OGG, M4A or FLAC. |
| `language`   | string  | no       | `"auto"` | Language code from the supported list, or `"auto"` for automatic detection. |
| `preprocess` | string  | no       | `"false"` | `"true"` to apply DSP chain (high-pass filter, noise reduction, normalization). Adds ~0.5s latency. Useful for noisy environments. |

#### Response `200 OK`

```json
{
  "transcript":    "The transcribed text as a single string.",
  "language":      "fr",
  "duration_secs": 4.2
}
```

| Field           | Type   | Description                                  |
|-----------------|--------|----------------------------------------------|
| `transcript`    | string | Full transcribed text. Empty string if no speech detected. |
| `language`      | string or null | Requested language code, `null` with `"auto"`. |
| `duration_secs` | float  | Duration of the audio that was processed (seconds). |

#### Error Responses

| HTTP Status | `error` value                              | Cause                                      |
|-------------|--------------------------------------------|--------------------------------------------|
| `400`       | `"Champ 'audio' manquant"`                 | No `audio` field in the request.           |
| `400`       | `"Langue non supportee : <value>"`         | Unknown language code.                     |
| `422`       | `"Format audio non reconnu par ffmpeg"`    | Audio file is corrupt or unsupported format. |
| `500`       | `"Erreur interne lors de la transcription"` | GPU/model error during inference.          |

#### Examples

**curl:**
```bash
# French audio, explicit language
curl -X POST http://192.168.1.10:5000/api/transcribe-live \
  -F "audio=@recording.wav" \
  -F "language=fr"

# Auto language detection
curl -X POST http://192.168.1.10:5000/api/transcribe-live \
  -F "audio=@recording.webm" \
  -F "language=auto"

# With noise reduction
curl -X POST http://192.168.1.10:5000/api/transcribe-live \
  -F "audio=@recording.mp3" \
  -F "language=fr" \
  -F "preprocess=true"
```

**Python (requests):**
```python
import requests

with open("recording.wav", "rb") as f:
    response = requests.post(
        "http://192.168.1.10:5000/api/transcribe-live",
        files={"audio": ("recording.wav", f, "audio/wav")},
        data={"language": "fr"},
    )

data = response.json()
print(data["transcript"])   # "Bonjour, voici le texte dicte."
print(data["language"])     # "fr"
print(data["duration_secs"])  # 4.2
```

**JavaScript (fetch + MediaRecorder):**
```javascript
// After recording with MediaRecorder, audioBlob is available
async function transcribe(audioBlob, language = "fr") {
  const form = new FormData();
  form.append("audio", audioBlob, "recording.webm");
  form.append("language", language);

  const response = await fetch("http://192.168.1.10:5000/api/transcribe-live", {
    method: "POST",
    body: form,
  });

  if (!response.ok) {
    const err = await response.json();
    throw new Error(err.error);
  }

  const data = await response.json();
  return data.transcript;  // string
}
```

#### Performance expectations

| Audio duration | Typical response time (RTX 3090 / 4090) |
|----------------|-----------------------------------------|
| 5 seconds      | ~1-2 seconds                            |
| 15 seconds     | ~2-4 seconds                            |
| 30 seconds     | ~4-8 seconds                            |

First request after server startup may be slower (model warm-up).
One live request is admitted at a time. A second live request returns `429`.
If batch inference is using the GPU, live transcription returns `503` and can be retried.
The live request limits are 16 MiB and 120 seconds. Batch uploads are capped
at 512 MiB per request and 4 hours of decoded audio.

---

### 2. `GET /languages` - List supported languages

Returns the full map of supported language codes.

#### Request

```
GET /languages
```

No parameters.

#### Response `200 OK`

```json
{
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
  "ar":   "Arabe"
}
```

---

### 3. `POST /transcribe` - Async transcription from YouTube URL

Queues a transcription job for a link, or for a file already fetched by
`/download-video` (nothing is downloaded again). Returns immediately with a
`job_id`. Poll `/status/<job_id>` for progress and results.

#### Request

- **Content-Type:** `application/json`

```json
{
  "url":        "https://www.youtube.com/watch?v=...",
  "language":   "auto",
  "preprocess": false,
  "diarize":    false,
  "test_mode":  0
}
```

| Field        | Type    | Required | Default | Description                                    |
|--------------|---------|----------|---------|------------------------------------------------|
| `url`        | string  | one of the two | - | Video or audio URL.                            |
| `video_job_id` | string | one of the two | - | Finished `/download-video` job, video or sound only. `404` if unknown or expired, `409` if not finished. |
| `language`   | string  | no       | `"auto"` | Language code or `"auto"`.                    |
| `preprocess` | boolean | no       | `false` | Apply DSP noise reduction. Off by default: it can make the model drop punctuation and words. |
| `diarize`    | boolean | no       | `false` | Enable speaker diarization (requires HF_TOKEN).|
| `test_mode`  | integer | no       | `0`     | Truncate audio to N seconds (0 = full audio).  |
| `clip_start` | integer | no | `0` | Excerpt start in seconds, from 0 to 359999. |
| `clip_end` | integer | no | omitted | Excerpt end in seconds, from 1 to 359999. Omit to process through the end. |
| `num_speakers` | integer | no | omitted | Exact speaker count, from 1 to 20, when diarization is enabled. |
| `min_speakers` | integer | no | omitted | Optional lower bound, from 1 to 20. |
| `max_speakers` | integer | no | omitted | Optional upper bound, from 1 to 20. |

Specify either the exact count or the bounds. Invalid combinations return HTTP `400`.
An excerpt may last up to four hours. A custom range cannot be combined with a nonzero `test_mode`.
When four transcriptions have already been admitted, new requests return `429`.

#### Response `200 OK`

```json
{ "job_id": "550e8400-e29b-41d4-a716-446655440000" }
```

#### Error Response

```json
{ "error": "URL manquante" }
```

---

### 4. `POST /transcribe-file` - Async transcription from uploaded file

Queues a transcription job for a local audio/video file upload.

#### Request

- **Content-Type:** `multipart/form-data`

| Field        | Type    | Required | Default  | Description                                    |
|--------------|---------|----------|----------|------------------------------------------------|
| `file`       | file    | yes      | -        | Audio/video file (MP3, WAV, MP4, MKV, AVI, WebM, etc.). |
| `language`   | string  | no       | `"auto"` | Language code or `"auto"`.                    |
| `preprocess` | string  | no       | `"false"` | `"true"` / `"false"`. Off by default, see above. |
| `diarize`    | string  | no       | `"false"` | `"true"` to enable speaker diarization.      |
| `test_mode`  | string  | no       | `"0"`    | Truncate to N seconds for testing.             |

The speaker count and excerpt fields are accepted as decimal strings in the multipart form.

#### Response `200 OK`

```json
{ "job_id": "550e8400-e29b-41d4-a716-446655440000" }
```

---

### 5. `GET /status/<job_id>` - Poll async job status

Returns the full state of a queued or completed job.

#### Response `200 OK`

```json
{
  "status":          "done",
  "title":           "My recording.mp3",
  "transcript":      "Full transcribed text...",
  "language":        "fr",
  "model_used":      "Cohere Transcribe 2",
  "diarized":        false,
  "audio_available": true,
  "test_mode":       0,
  "duration_secs":   42.3,
  "error":           null,
  "speakers":        [],
  "segments": [
    { "start": 0.0, "end": 3.5, "text": "Bonjour.", "speaker": null }
  ],
  "logs": [
    { "ts": "14:32:01", "msg": "Conversion en WAV...", "level": "step" }
  ]
}
```

**`status` values:**

| Value          | Meaning                                          |
|----------------|--------------------------------------------------|
| `"queued"`     | Job is waiting to start.                         |
| `"downloading"` | Downloading audio from YouTube.                 |
| `"preparing"` | Converting or preprocessing the audio.          |
| `"waiting_gpu"` | Waiting for the GPU.                          |
| `"transcribing"` | Model is running inference.                    |
| `"diarizing"` | Identifying speakers.                           |
| `"done"`       | Transcription complete. `transcript` is populated. |
| `"error"`      | Failed. See `error` field for reason.            |

**`segments`** (one sentence per segment without diarization):
```json
[
  { "start": 0.0, "end": 3.5, "text": "First sentence.", "speaker": null },
  { "start": 3.5, "end": 7.2, "text": "Second sentence.", "speaker": "Locuteur 1" }
]
```

Sentences made only of backchannels or hesitations ("Ouais.", "Hum.", "Oui, d'accord.")
are left out of the text and of the segments, with or without diarization, unless they
follow a question: then they are an answer and are kept.
Diarized segments are passages: words are attributed by sentence, a voice switch of
fewer than three words inside a sentence is treated as attribution noise, a voice can
only change inside a sentence on a capitalized word (the model capitalizes the start of
a new speaking turn), otherwise the sentence takes its majority voice, a word between
two turns takes the voice of a turn ending or starting within 2 seconds, and successive
sentences of the same voice are joined while pauses stay under 1.5 s and the passage under
30 s. The diarized `transcript` reads like a clerk's record: one paragraph per speaking
turn, separated by a blank line, in the form `LOCUTEUR 1 (01:20) : text` (start time,
`h:mm:ss` past one hour). A turn that stops mid-sentence ends with `...`, and
`(propos simultanés)` follows the passage during which both voices speak for at least 1 s.
Diarized segments also include a stable `speaker_id` within the job. The corresponding
speaker metadata includes `speech_secs`. `diarization_turns` contains the exclusive
speaker intervals used for text attribution. `diarization_raw_turns` contains all
speaker intervals as `{start, end, speaker}`, including simultaneous speech, and is
`null` when speaker detection did not complete. `diarization_overlaps` lists the
`{start, end}` intervals with at least two speakers detected. `?summary=1` omits
transcript, segments, speakers, diarization data, subtitles and logs while polling. The summary
includes `processed_secs` when available.

For an excerpt, `source_range` contains `{start, end}` in seconds relative to the
original media. Transcript and subtitle timings are relative to the excerpt audio.

If speaker detection fails after transcription succeeds, the status remains `done`.
`diarization_warning` contains a user-facing explanation. The transcript and timed
segments remain available, and `rediarize_available` indicates whether detection can be retried.

**`speakers`** (when `diarize=true`):
```json
[
  {
    "id": "SPEAKER_00",
    "label": "Locuteur 1",
    "clip_start": 1.2,
    "clip_end": 9.2,
    "excerpt": "First words of this speaker..."
  }
]
```

#### Error Response `404`

```json
{ "error": "Job introuvable" }
```

---

### 6. `GET /logs/<job_id>` - Get job logs

Returns the real-time activity log for an async job. Useful for showing
progress details to the user.

#### Response `200 OK`

```json
{
  "logs": [
    { "ts": "14:32:01", "msg": "Conversion en WAV 16kHz mono...", "level": "step" },
    { "ts": "14:32:02", "msg": "WAV généré : 12.4 Mo @ 16000Hz mono", "level": "success" },
    { "ts": "14:32:05", "msg": "Transcription terminée.", "level": "success" }
  ]
}
```

**`level` values:** `"step"`, `"model"`, `"success"`, `"error"`, `"info"`

The server stores the latest 256 events per job. Pass `?since=0` on the first request
and then send the previous response's `next` value as the cursor.

---

### 7. `GET /download-audio/<job_id>` - Download processed audio

Returns the audio of the result as a lossless mono FLAC file at the source
sample rate (only available when `audio_available: true` in the job status).
It is the only audio kept for a job; the web page also plays it from this URL.

#### Response `200 OK`
- Content-Type: `audio/flac`
- Content-Disposition: `attachment; filename="<title>.flac"`

---

### 8. `GET /speaker-audio/<job_id>/<speaker_id>` - Download speaker clip

Returns a short MP3 clip (~8s) for a specific speaker, identified by their
`id` field from the `speakers` array. Only available on diarized jobs.

#### Response `200 OK`
- Content-Type: `audio/mpeg`

---

### 9. `GET /test-diarize` - Test diarization setup

Verifies that the HuggingFace token and pyannote pipeline are correctly
configured. Does not process any audio.

#### Response `200 OK`

```json
{ "ok": true, "message": "Pipeline pyannote chargé — connexion et token valides." }
```

or on failure:

```json
{ "ok": false, "error": "401 Client Error: Unauthorized..." }
```

---

### 10. `POST /download-video` - Async video or sound-only download

Downloads the complete video with yt-dlp. Separate streams are merged into MP4.
Videos already in a single file may keep their original container. With
`"quality": "audio"`, only the sound is kept, as M4A (or MP3 when the source is MP3). Progress is
exposed through `GET /status/<job_id>`.

#### Request

- **Content-Type:** `application/json`

| Field     | Type   | Required | Default  | Description                                              |
|-----------|--------|----------|----------|----------------------------------------------------------|
| `url`     | string | yes      | -        | Any `http(s)://` URL supported by yt-dlp. Playlists are ignored (single video only). |
| `quality` | string | no       | `"best"` | `"best"`, `"1080"`, `"720"`, `"480"`, `"240"` (light video) or `"audio"` (sound only). A number is the short side of the frame; the nearest larger size is taken when the site has none that small. |

#### Response `200 OK`

```json
{ "job_id": "abc-123" }
```

#### Job status specifics

Video jobs have `"kind": "video"` and use the statuses `queued`, `downloading`,
`merging`, `done` and `error`. Extra fields:

```json
{
  "kind":            "video",
  "progress":        { "percent": 42.0, "speed": 3500000.0, "eta": 75, "stream": 1 },
  "video_available": true,
  "audio_only":      false,
  "video_ext":       "mp4",
  "file_size_mb":    182.4
}
```

`progress.percent` restarts for each stream (`stream` 1 = video, 2 = audio when
they are downloaded separately). `speed` is in bytes/s, `eta` in seconds.

#### Error Responses

| HTTP Status | `error` value                                  |
|-------------|------------------------------------------------|
| `400`       | `"URL manquante"`                              |
| `400`       | `"URL invalide : http:// ou https:// attendu"` |
| `400`       | `"Qualité non supportée : <value>"`            |

---

### 11. `GET /download-video-file/<job_id>` - Retrieve the downloaded video

Returns the video file once `video_available: true`. The filename uses the
actual container extension. Completed job state and downloadable media expire
after 24 hours. Jobs are held in memory and become unavailable after restart.

#### Response `200 OK`
- Content-Disposition: `attachment; filename="<title>.mp4"`

---

### 12. `POST /rediarize/<job_id>` - Recalculate speakers of an existing transcription

Use the ID of the original completed transcription when its status reports
`rediarize_available: true`. Send a JSON object with the optional speaker count
fields, for example `{"num_speakers": 2}`, or `{}` for automatic detection.
The endpoint returns a new `job_id` in the same transcription queue. It returns
`404` if the original job or audio has expired, `409` if it has no timed source,
and `429` if the queue is full.

Poll the new job as usual. Its `kind` is `rediarization`, and its `segments`
share the exact timings and order of the original result. Apply only the new
`speaker_id` and `speaker` fields when an editor already holds corrected text.
Fetch speaker clips using the new ID and the playback audio using the original ID.

### 13. `GET /voice-signatures/<job_id>` - Fetch temporary speaker vectors

For a completed diarization, returns `{model, voices}` where `voices` maps
speaker IDs to normalized feature vectors. Compare only vectors with the same
`model` identifier. Speakers with less than five seconds of detected solo speech
are skipped. Unavailable or expired jobs return `404`.

The server returns this endpoint with `Cache-Control: no-store`. Job vectors
expire with the job. The interface stores user-selected profiles in the current
browser and compares them locally. Profiles are only saved by an explicit action.

### 14. `POST /review-voices/<job_id>` - Compare speaker passages with references

Send `{}` to review the original diarization. After a recalculation, set
`analysis_id` to the ID returned by `/rediarize` for this recording. Optionally
send `confirmed`, an array of speaker IDs whose preview clips have been checked
by the listener. This requires retained source audio and at least two detected
speakers in the selected analysis.

Poll the returned `job_id` as usual. The completed `voice_review` job contains
`voice_review` with `reference_speakers`, `checked_passages`, `suggestions`, and
`uncertain_passages` (`{index, from}` entries for ambiguous assignments).
Each suggestion has `kind` (`merge` or `passage`), `from` and `to` speaker IDs,
and `passage` and `reference` time ranges in seconds. For `passage`, `index` is
the zero-based segment position and `from` may be `null`. The server leaves the
transcript and speaker assignments intact. Polling with `?summary=1` omits
`voice_review`.

### 15. `GET /voice-samples/<job_id>?voices=<ids>&name=<name>` - Download voice samples

Returns a ZIP of every passage where the given voice speaks alone, for voice
cloning. `job_id` is the diarization shown (the transcription job, or the ID
returned by `/rediarize`). `voices` is a comma-separated list of speaker IDs,
several when voices were merged. `name` names the folder and files.

A passage is 2 to 15 s of consecutive words of that voice, cut at sentence ends
and pauses over 0.5 s, and kept only when no other voice, overlaps included, is
heard within 0.2 s. The archive follows the LJSpeech layout: `wavs/` (mono WAV,
16-bit, at the sample rate of the original recording), `metadata.csv`
(`id|text|text`, text from the transcription), `reference.wav` and
`reference.txt` (the passage closest to 10 s), and `LISEZMOI.txt`.

Available while `voice_samples_available` is true: every transcription keeps the
original-rate audio and the timed words for 24 hours, and a later voice detection
(`/rediarize`) makes the samples available for a result transcribed without it.
Returns `404` when unavailable or when no passage is long enough, `400` for an
unknown speaker ID.

### 16. `POST /export-player/<job_id>` - Download a standalone listening page

Builds one self-contained HTML file: the audio (AAC mono 32 kbit/s in M4A, embedded),
the transcript and a player. It opens offline in any browser. Clicking a word or
a speaker name seeks the audio; during playback the word heard is highlighted and
followed. Readers can correct the text (kept in their browser's local storage) and
download the audio, the transcript (`.txt`, clerk format) or both (`.zip`).

Body: `{"title": "...", "segments": [{"start", "end", "text", "speaker", "simultaneous"}]}`,
the segments as displayed (corrected text, speaker names). `job_id` is the
transcription job. Word timings are added to every segment whose text still
matches the transcription; a corrected segment seeks to its start. Returns
`404` when the job or its audio has expired, `400` for an invalid body.

### 17. `POST /read-subtitles` - Read burned-in subtitles of a video

Reads the text drawn into the frames (social-media captions, French or English)
on the GPU and returns a timed record without duplicates. The job shares the
transcription queue. From a link, only the video stream is fetched, at 720 pixels
on its short side (720x1280 for a vertical video).

Body (JSON), exactly one of `url` and `video_job_id`:

| Field          | Type    | Default   | Description |
|----------------|---------|-----------|-------------|
| `url`          | string  | -         | `http(s)://` link supported by yt-dlp |
| `video_job_id` | string  | -         | finished `/download-video` job; its file is linked into the new job, which keeps running if the video job expires |
| `zone`         | string  | `"ecran"` | `ecran` (whole frame), `haut` (top half), `milieu` (25-75 %), `bas` (bottom half) |
| `clip_start`   | integer | `0`       | excerpt start, in seconds |
| `clip_end`     | integer | -         | excerpt end, in seconds |

Returns `{"job_id"}`. Errors: `400` invalid body, `404` video job unknown or
expired, `409` video job of another kind, not finished or sound only, `429` queue full.

The status has `"kind": "subtitles"`, goes through `queued`, `downloading` (link
only), `reading`, then `done` or `error`. `processed_secs` and `duration_secs`
cover the excerpt only. An excerpt starting after the end of the video fails
with an error, not an empty record. When done:

```json
{
  "subtitles":  [{ "start": 1.0, "end": 2.1, "text": "Bonjour à tous" }],
  "transcript": "00:01 Bonjour à tous on y va",
  "model_used": "PaddleOCR PP-OCRv5 latin (RapidOCR 3.10.1)"
}
```

`subtitles` keeps each caption chunk with its own timing, counted from the start
of the video even for an excerpt. `transcript` joins chunks less than 1.5 s
apart into one line, prefixed by its time; a line also ends at a sentence end
and after 10 s. A video without captions finishes `done` with an
empty list. Text that stays at the same place for most of the video (a T-shirt,
a logo) is dropped, then only the horizontal bands holding many different
texts with letters (the caption bands, at least 20 % of the richest band) are
kept. When the richest band holds fewer than 8 texts, nothing is dropped.
Background text crossing a caption band can remain in the record.

On the whole frame (`ecran`), when the text kept outside the zone centred on the
richest caption band has less than half its texts (most often a filmed
document), the record is limited to that zone, filtered again from the same
frames without a second reading. The status then holds `"zone_applied": "bas"`
(or `haut`, `milieu`) and the whole-frame record in `full_subtitles` and
`full_transcript`, which keep any caption shown elsewhere. The video itself is not kept:
download it first with `/download-video` to keep it.

### 18. `GET /subtitles/<job_id>.<srt|txt|json>` - Download the subtitle record

`srt` and `json` keep every chunk with its timing, `txt` is the `transcript`
text. Returns `404` when the job is not a finished subtitle job or the format
is unknown.

## Error Format

All error responses follow the same structure:

```json
{ "error": "<human-readable message>" }
```

---

## Typical Client Workflow - Push-to-Talk

```
1. User presses record button
      -> start MediaRecorder (browser) or PyAudio stream

2. User releases record button
      -> stop recording, collect audio blob/bytes

3. POST /api/transcribe-live
      body: { audio: <blob>, language: "fr" }

4. Await response (1-8 seconds depending on duration)
      -> { transcript: "...", language: "fr", duration_secs: 5.1 }

5. Display transcript to user
```

## Typical Client Workflow - Async Long File

```
1. POST /transcribe-file   ->  { job_id: "abc-123" }

2. Poll GET /status/abc-123  every 1500ms
      while status not in ["done", "error"]

3. When status == "done"
      -> read job.transcript

4. Optionally GET /download-audio/abc-123  for the audio file
```

---

## Notes for Client Implementation

- **Audio format for browser recording:** Chrome and Firefox both produce
  `audio/webm` via `MediaRecorder`. Pass this directly - ffmpeg handles it.
- **No auth:** No API key or session token needed. The server is intended for
  LAN use only.
- **Concurrent requests:** The GPU handles one inference operation at a time.
  Use the batch endpoint for recordings longer than two minutes.
- **Cold start:** Cohere Transcribe 2 loads before readiness. Community-1 loads on
  its first use, so the first diarized job can take longer.
- **Server address:** LEX-IA listens on `0.0.0.0:5000`. Find the host machine's
  LAN IP with `ipconfig` (Windows) or `ip addr` (Linux).
