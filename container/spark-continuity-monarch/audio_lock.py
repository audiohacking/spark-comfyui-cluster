"""Audio references kept as the shot's own sound: laid on the sound lane.

An audio reference on a card only conditions H3: the model writes a new
soundtrack in its style, even with the take set to `copy` and the prompt saying
`fully_copy`. Measured on the cluster with the same song, portrait and seed:
as a card reference the render's audio correlated 0.17 with the source; laid on
Continuity's sound lane (the waveform written into the audio latent and masked
out of the denoise) it correlated 0.98 at zero offset, and the picture sang to it.

So a card's audio reference that asks for the sound itself — the default take
("sounds like") or `copy` — and a video referenced for its sound alone, is also
placed on the lane: at the shot's start, from the reference's trim start (or
the file's), for as long as the shot runs, the trim lasts and the file has. Its
take becomes `copy`, so the prompt describes it as reused audio, and the
reference stays on the card so `@handle` and `<Audio N>` in prompts still
resolve. The `voice`, `music` and `ambience` takes are imitation by request and
are left alone. A shot the user already covered on the lane keeps the user's
lane; one stream holds one sound, so only the first such reference of a shot is
laid down.

Nothing is changed in Continuity's files: `compile.timeline_payloads` is
wrapped once Continuity is loaded, on a copy of the piece.
"""
from __future__ import annotations

import copy
import functools
import logging
import sys

log = logging.getLogger("spark.audio_lock")

_MARK = "_spark_audio_lock"
_COMPILE = ".creator.compile"
_MEDIA = ".creator.media"
_SOUND = ".creator.sound"
LOCKED_TAKES = ("full", "copy")
_state = {"installed": False, "reason": "not attempted", "locked": 0, "last": ""}


def status() -> dict:
    return dict(_state)


def _module(suffix):
    for name, module in list(sys.modules.items()):
        if module is not None and name.endswith(suffix):
            return module
    return None


def _file_seconds(media, filename):
    """The file's audio length in seconds, or None when it cannot be read here
    (the render then refuses or cuts it exactly as it would have)."""
    try:
        import av
        with av.open(media.resolve(filename)) as container:
            streams = [s for s in container.streams if s.type == "audio"]
            if not streams:
                return None
            stream = streams[0]
            if stream.duration is not None and stream.time_base is not None:
                return float(stream.duration * stream.time_base)
            if container.duration is not None:
                return container.duration / 1_000_000
    except Exception as exc:  # noqa: BLE001 - a probe failure must not stop the render
        log.warning("audio lock: could not read the length of %s: %s", filename, exc)
    return None


def _wants_lock(asset):
    if not isinstance(asset, dict) or (asset.get("role") or "reference") != "reference":
        return False
    sound = asset.get("kind") == "audio" or (
        asset.get("kind") == "video" and asset.get("track") == "sound")
    return sound and (asset.get("takes") or "full") in LOCKED_TAKES and bool(asset.get("filename"))


def lock(compiler, media, sound, data):
    """-> (piece, notes): `data` with its shots' audio references laid on the
    lane, or `data` itself when there is nothing to lay down."""
    if not isinstance(data, dict):
        return data, []
    piece = compiler.as_piece(copy.deepcopy(data))
    segments = piece.get("segments")
    if not isinstance(segments, list) or not any(
            isinstance(s, dict) and any(_wants_lock(a) for a in s.get("assets") or [])
            for s in segments):
        return data, []

    rules = compiler.rules_of(piece)
    segments = compiler.timeline_segments(piece)
    runs = compiler.timeline_runs(piece, segments)
    windows = compiler.timeline_windows(piece, segments, runs)
    total = sum(w.frames for w in windows)
    lane = list(piece.get("sound") or [])
    taken = [(b.at, b.end) for b in sound.parse(lane, rules, max(total, 1))]
    notes = []

    for (start, end), window in zip(runs, windows):
        at = window.at
        for index in range(start, end):
            segment = segments[index]
            seconds = compiler._duration_seconds(segment)
            frames = window.frames if end - start == 1 else round(seconds * rules.fps)
            span = (at, min(at + frames, window.at + window.frames))
            at += frames
            if compiler.is_clip(segment) or span[1] - span[0] <= 0:
                continue
            asset = next((a for a in segment.get("assets") or [] if _wants_lock(a)), None)
            if asset is None:
                continue
            handle = asset.get("handle") or "?"
            if any(a < span[1] and span[0] < b for a, b in taken):
                notes.append(f"@{handle} (shot {index + 1}): the sound lane already covers "
                             "this shot; the lane is kept and the reference stays a reference")
                continue
            trim = asset.get("trim") or {}
            in_s = float(trim.get("start") or 0.0)
            length = (span[1] - span[0]) / rules.fps
            if trim.get("end") is not None:
                length = min(length, float(trim["end"]) - in_s)
            file_s = _file_seconds(media, asset["filename"])
            if file_s is not None:
                length = min(length, file_s - in_s)
            if length < sound.MIN_SECONDS:
                notes.append(f"@{handle} (shot {index + 1}): {length:.2f} s of audio is too "
                             "short to lay down; it stays a reference")
                continue
            at_s = span[0] / rules.fps
            block = {"filename": asset["filename"], "at_s": round(at_s, 3),
                     "in_s": round(in_s, 3), "out_s": round(in_s + length, 3)}
            lane.append(block)
            taken.append((span[0], span[0] + max(1, round(length * rules.fps))))
            asset["takes"] = "copy"
            notes.append(f"@{handle} (shot {index + 1}): {in_s:.2f}-{in_s + length:.2f} s of "
                         f"{asset['filename']} kept as the shot's sound from {at_s:.2f} s")

    if not any("kept as" in n for n in notes):
        return data, notes
    piece["sound"] = lane
    sound.parse(lane, rules, max(total, 1))  # refuse here, by name, rather than mid-render
    return piece, notes


def _wrap(compiler, media, sound):
    current = compiler.timeline_payloads
    if getattr(current, _MARK, False):
        return

    @functools.wraps(current)
    def timeline_payloads(data, *args, **kwargs):
        try:
            piece, notes = lock(compiler, media, sound, data)
        except Exception as exc:  # noqa: BLE001 - never block a render on the helper
            log.warning("[MiniMax] audio lock skipped: %s", exc)
            piece, notes = data, []
        for note in notes:
            log.info("[MiniMax] %s", note)
        if piece is not data:
            _state["locked"] += 1
            _state["last"] = "; ".join(notes)
        return current(piece, *args, **kwargs)

    setattr(timeline_payloads, _MARK, True)
    compiler.timeline_payloads = timeline_payloads


def install() -> bool:
    if _state["installed"]:
        return True
    compiler, media, sound = _module(_COMPILE), _module(_MEDIA), _module(_SOUND)
    if compiler is None or media is None or sound is None:
        _state["reason"] = "Continuity not loaded"
        return False
    needed = [(compiler, n) for n in ("timeline_payloads", "as_piece", "rules_of",
                                      "timeline_segments", "timeline_runs",
                                      "timeline_windows", "_duration_seconds", "is_clip")]
    needed += [(sound, "parse"), (sound, "MIN_SECONDS"), (media, "resolve")]
    missing = [n for m, n in needed if not hasattr(m, n)]
    if missing:
        _state["reason"] = "Continuity changed: missing " + ", ".join(missing)
        log.warning("audio lock not installed: %s", _state["reason"])
        return False
    _wrap(compiler, media, sound)
    _state.update(installed=True, reason="")
    log.info("audio lock installed: shot audio references are kept as the shot's sound")
    return True
