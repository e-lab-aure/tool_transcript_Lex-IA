"""Verification acoustique de tours de parole par des extraits de reference."""

from itertools import batched, combinations

import numpy as np
import soundfile as sf
import torch
from pyannote.core import Segment, Timeline


WINDOW_SECONDS = 2.0
MIN_PASSAGE_SECONDS = 0.5
BATCH_SIZE = 32
REFERENCE_AGREEMENT = 0.60
PASSAGE_MIN_SCORE = 0.82
PASSAGE_MIN_MARGIN = 0.12
REVIEW_MIN_SCORE = 0.67
REVIEW_MIN_MARGIN = 0.06
MERGE_MIN_SCORE = 0.88
OVERLAP_TOLERANCE = 0.2


def _timeline(turns):
    return Timeline(Segment(turn["start"], turn["end"]) for turn in turns).support()


def _windows(span, limit):
    count = min(limit, int(span.duration / WINDOW_SECONDS))
    if count == 0:
        return []
    distance = span.duration - WINDOW_SECONDS
    offsets = [distance / 2] if count == 1 else np.linspace(0, distance, count)
    return [Segment(float(span.start + offset), float(span.start + offset + WINDOW_SECONDS)) for offset in offsets]


def _reference_windows(timeline, confirmed_clip):
    confirmed = None
    if confirmed_clip:
        clip = Segment(confirmed_clip["clip_start"], confirmed_clip["clip_end"])
        solo = max(timeline.crop(clip), key=lambda span: span.duration, default=None)
        if solo:
            confirmed = next(iter(_windows(solo, 1)), None)

    chosen = [confirmed] if confirmed else []
    spans = sorted(timeline, key=lambda span: span.duration, reverse=True)
    for limit in (1, 3):
        for span in spans:
            for window in _windows(span, limit):
                if all(not (window & existing) for existing in chosen):
                    chosen.append(window)
                    if len(chosen) == 3:
                        return chosen, confirmed
    return chosen, confirmed


def _embed(audio, windows, encoder):
    windows = sorted(set(windows))
    sample_count = round(audio.samplerate * WINDOW_SECONDS)
    vectors = {}
    for offset in range(0, len(windows), BATCH_SIZE):
        batch = windows[offset:offset + BATCH_SIZE]
        clips = []
        for window in batch:
            audio.seek(round(window.start * audio.samplerate))
            clips.append(audio.read(sample_count, dtype="float32", fill_value=0))
        features = encoder(torch.from_numpy(np.stack(clips))[:, None, :])
        for window, vector in zip(batch, features, strict=True):
            norm = np.linalg.norm(vector)
            if np.isfinite(norm) and norm > 0:
                vectors[window] = vector / norm
    return vectors


def _trusted_references(windows, confirmed, vectors):
    valid = {window: vectors[window] for window in windows if window in vectors}
    if confirmed in valid:
        anchor = valid[confirmed]
        return {window: vector for window, vector in valid.items() if vector @ anchor >= REFERENCE_AGREEMENT}
    return {window: vector for window, vector in valid.items()
            if any(window != other and vector @ reference >= REFERENCE_AGREEMENT
                   for other, reference in valid.items())}


def _candidate_windows(segments, solo_turns, overlaps):
    for index, segment in enumerate(segments):
        span = Segment(segment["start"], segment["end"])
        if span.duration < MIN_PASSAGE_SECONDS or overlaps.crop(span).duration() > OVERLAP_TOLERANCE:
            continue
        if span.duration < WINDOW_SECONDS:
            # Pour une replique courte, le contexte doit venir du meme tour de parole seule.
            for turn in solo_turns.crop(span, mode="loose"):
                if span in turn and turn.duration >= WINDOW_SECONDS:
                    start = min(max(span.middle - WINDOW_SECONDS / 2, turn.start), turn.end - WINDOW_SECONDS)
                    yield index, span, [Segment(start, start + WINDOW_SECONDS)]
                    break
            continue
        clean = solo_turns.crop(span)
        if clean.duration() < 0.80 * span.duration:
            continue
        pieces = sorted(clean, key=lambda piece: piece.duration, reverse=True)
        windows = [window for piece in pieces[:2] for window in _windows(piece, 2)][:2]
        if windows and (span.duration < 2 * WINDOW_SECONDS or len(windows) == 2):
            yield index, span, windows


def _independent_references(span, windows, references, confirmed):
    # Le passage teste est retire des references pour eviter de comparer un extrait a lui-meme.
    tested = Segment(min(span.start, windows[0].start), max(span.end, windows[0].end))
    independent = {speaker: {clip: vector for clip, vector in group.items() if not (clip & tested)}
                   for speaker, group in references.items()}
    if any(len(group) < 2 and confirmed[speaker] not in group for speaker, group in independent.items()):
        return None
    return independent


def _passage_matches(windows, vectors, independent):
    for window in windows:
        ranked = sorted(((float(np.median([vectors[window] @ vector for vector in group.values()])), speaker)
                         for speaker, group in independent.items()), reverse=True)
        score, speaker = ranked[0]
        yield speaker, score, score - ranked[1][0]


def _range(span):
    return {"start": round(span.start, 3), "end": round(span.end, 3)}


def _merge_suggestions(references, activity):
    for first, second in combinations(references, 2):
        left, right = references[first], references[second]
        if (min(len(left), len(right)) < 2
                or activity[first].crop(activity[second]).duration() > OVERLAP_TOLERANCE):
            continue
        scores = [(float(a @ b), first_clip, second_clip) for first_clip, a in left.items()
                  for second_clip, b in right.items()]
        if np.median([score for score, *_ in scores]) >= MERGE_MIN_SCORE:
            _, first_clip, second_clip = max(scores, key=lambda item: item[0])
            yield {"kind": "merge", "from": second, "to": first,
                   "passage": _range(second_clip), "reference": _range(first_clip)}


def review_voices(source, analysis, confirmed_ids, encoder):
    """Compare les passages de parole seule et renvoie des propositions sans modifier le texte."""
    with sf.SoundFile(source) as audio:
        duration = len(audio) / audio.samplerate
        turns = analysis["diarization_raw_turns"] or []
        speakers = analysis["speakers"]
        activity = {item["id"]: _timeline(turn for turn in turns if turn["speaker"] == item["id"])
                    for item in speakers}
        overlaps = _timeline(analysis["diarization_overlaps"])
        clear = overlaps.gaps(support=Segment(0, duration))
        solo_activity = {speaker: timeline.crop(clear) for speaker, timeline in activity.items()}
        solo_turns = Timeline(span for timeline in solo_activity.values() for span in timeline)
        reference_sets = {
            item["id"]: _reference_windows(solo_activity[item["id"]], item if item["id"] in confirmed_ids else None)
            for item in speakers
        }
        reference_vectors = _embed(audio, (window for windows, _ in reference_sets.values() for window in windows), encoder)
        references = {speaker: group for speaker, (windows, confirmed) in reference_sets.items()
                      if (group := _trusted_references(windows, confirmed, reference_vectors))}
        result = {"reference_speakers": sorted(references), "checked_passages": 0,
                  "suggestions": [], "uncertain_passages": []}
        if len(references) < 2:
            return result
        result["suggestions"] = list(_merge_suggestions(references, activity))
        if len(references) < len(speakers):
            return result

        confirmed = {speaker: anchor for speaker, (_, anchor) in reference_sets.items()}
        candidates = ((index, span, windows, independent)
                      for index, span, windows in _candidate_windows(analysis["segments"], solo_turns, overlaps)
                      if (independent := _independent_references(span, windows, references, confirmed)))
        for batch in batched(candidates, BATCH_SIZE):
            vectors = _embed(audio, (window for _, _, windows, _ in batch for window in windows), encoder)
            for index, span, windows, independent in batch:
                if not all(window in vectors for window in windows):
                    continue
                result["checked_passages"] += 1
                matches = list(_passage_matches(windows, vectors, independent))
                speaker = matches[0][0]
                previous = analysis["segments"][index].get("speaker_id")
                if speaker != previous and all(winner == speaker and score >= PASSAGE_MIN_SCORE
                                               and margin >= PASSAGE_MIN_MARGIN for winner, score, margin in matches):
                    group = independent[speaker]
                    reference = max(group, key=lambda clip: vectors[windows[0]] @ group[clip])
                    result["suggestions"].append({"kind": "passage", "index": index, "from": previous, "to": speaker,
                                                   "passage": _range(span), "reference": _range(reference)})
                elif any(winner != previous and score >= REVIEW_MIN_SCORE and margin >= REVIEW_MIN_MARGIN
                         for winner, score, margin in matches):
                    result["uncertain_passages"].append({"index": index, "from": previous})
        return result
