"""Audio references cut to the generation's window, the way reference videos are.

Continuity bounds a reference video by the generation's length: `media.load_all`
hands the decoder a window that starts at the trim's start (or the file's) and
runs no longer than the generation plus two frames of slack
(`media._decode_window`), and the soundtrack of a `picture+sound` video is cut
to that same window. A standalone audio reference, and a video referenced for
its sound alone, were left out on purpose ("a long music cue is an ordinary
thing to cite"): with no trim the whole file went to the audio VAE, and with a
trim longer than the generation the whole trim did. A 10-second render cited a
101-second song in full, and the model had all of it as context, not the
seconds the shot is about.

With this in place every audio reference goes through the video's window:
the same start, the same cap (`align_frame_count(frames) / 24` seconds plus
two frames), cut by `media._cut_audio` as the video's soundtrack is. A trim
shorter than the generation is kept as it was.

The reference-latent cache key of an audio reference gains the generation's
frame count, as a video's already carries it: the window depends on it, and a
latent encoded from a whole file must not be found again for a bounded one.

Nothing is changed in Continuity's files: `media.load_all` and
`encode._ref_key` are wrapped once Continuity is loaded.
"""
from __future__ import annotations

import functools
import logging
import sys

log = logging.getLogger("spark.audio_window")

_MARK = "_spark_audio_window"
_MEDIA = ".creator.media"
_ENCODE = ".creator.families.h3.encode"
_state = {"installed": False, "reason": "not attempted", "bounded": 0, "last": ""}


def status() -> dict:
    return dict(_state)


def _module(suffix):
    for name, module in list(sys.modules.items()):
        if module is not None and name.endswith(suffix):
            return module
    return None


def window(media, asset, frames):
    """(start, end) seconds of `asset` the generation can use: the reference
    video's window (`media._decode_window` with `load_all`'s limit)."""
    limit = media.align_frame_count(max(5, int(frames))) / media.TARGET_FPS
    start, duration = media._decode_window(asset.trim, limit)
    return start, start + duration


def _bounded_loader(media, asset, frames):
    def decode():
        start, end = window(media, asset, frames)
        audio = media.load_audio(asset.filename)
        length = audio["waveform"].shape[-1] / audio["sample_rate"]
        cut = media._cut_audio(asset.filename, audio, (start, end))
        kept = cut["waveform"].shape[-1] / cut["sample_rate"]
        _state["bounded"] += 1
        _state["last"] = f"@{asset.handle}: {start:.2f}-{start + kept:.2f} s of {length:.2f} s"
        log.info("[MiniMax] @%s audio: %.2f-%.2f s of %s (%.2f s long), the generation's "
                 "window%s", asset.handle, start, start + kept, asset.filename, length,
                 "" if asset.trim is None else
                 f" within the trim {asset.trim[0]:.2f}-{asset.trim[1]:.2f} s")
        return {"audio": cut}
    return media.Deferred(decode)


def _wrap_load_all(media):
    current = media.load_all
    if getattr(current, _MARK, False):
        return True

    @functools.wraps(current)
    def load_all(compiled):
        loaded = current(compiled)
        frames = int(getattr(compiled, "frames", 0) or 0)
        for asset in getattr(compiled, "ref_audios", None) or []:
            if asset.handle in loaded:
                loaded[asset.handle] = _bounded_loader(media, asset, frames)
        return loaded

    setattr(load_all, _MARK, True)
    media.load_all = load_all
    return True


def _wrap_ref_key(enc):
    current = enc._ref_key
    if getattr(current, _MARK, False):
        return True

    @functools.wraps(current)
    def _ref_key(kind, asset, print_of_vae, compiled):
        parts = current(kind, asset, print_of_vae, compiled)
        if parts is not None and kind == "audio":
            parts = {**parts, "gen_frames": compiled.frames, "window": "video"}
        return parts

    setattr(_ref_key, _MARK, True)
    enc._ref_key = _ref_key
    return True


def install() -> bool:
    """Wrap Continuity once it is loaded. Never raises. -> True when in place."""
    if _state["installed"]:
        return True
    try:
        media, enc = _module(_MEDIA), _module(_ENCODE)
        if media is None or enc is None:
            _state["reason"] = "Continuity is not loaded"
            return False
        missing = [name for name in ("load_all", "load_audio", "_cut_audio", "_decode_window",
                                     "align_frame_count", "TARGET_FPS", "Deferred")
                   if not hasattr(media, name)]
        if not hasattr(enc, "_ref_key"):
            missing.append("encode._ref_key")
        if missing:
            _state["reason"] = "Continuity internals moved: " + ", ".join(missing)
            log.warning("Continuity: audio reference window not installed (%s)", _state["reason"])
            return False
        ok = _wrap_load_all(media) and _wrap_ref_key(enc)
        _state.update(installed=ok, reason="")
        log.info("Continuity: audio references cut to the generation's window, as video is")
        return ok
    except Exception:  # noqa: BLE001 - never fail a load over this
        log.exception("Continuity: audio reference window not installed")
        _state["reason"] = "install failed"
        return False
