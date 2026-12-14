"""A blended seam's sound off the pass's own latent, not decoded and encoded again.

On a blended seam (feather > 1) Continuity hands the next segment the
previous pass's sampler latent, and slices the inherited picture off it
(encode._context_run). The inherited sound still takes the long road: the
pass's soundtrack is decoded (vae_decode_audio, which also scales a loud
track down), spilled, its tail read back, and encoded with the audio VAE
again (encode._seam_audio). Every seam pays that round trip on the sound
the next pass continues, and down a strip the losses stack.

With this on, that one block is the last N audio steps of the same latent,
where N is the row count the re-encode would have produced (_rows: core's
VAE.encode crops the tail to whole 800-sample steps, so a 22-frame tail of
29333 samples encodes to 36 rows), placed by Continuity exactly where it
places the re-encoded block (the same end frame, the same row count). The layout, the
prompt and the picture are untouched; only the numbers in that block change,
from a reconstruction to the ones the model made.

Used only where the latent is the pass that was delivered, which Continuity
already guarantees for the latent it hands over (no face pass, no motion fix,
no trimmed tail; core/emit.py). A seam restore hands over its own latent,
whose sound is empty, so a restored seam keeps the decoded road, as does
anything else that does not check out (logged). The seam into a supplied clip
is not affected.

Off by default until A/B'd on renders. SPARK_SEAM_AUDIO=latent turns it on
at startup; POST /spark/seam-audio {"mode": "latent" | "decoded"} switches a
running driver, and the segment node's cache key follows the mode, so the
same prompt re-renders after a switch.
"""
from __future__ import annotations

import importlib
import logging
import math
import os
import sys
import threading

log = logging.getLogger("spark.seam_audio")

MODES = ("decoded", "latent")
_ENCODE = ".creator.families.h3.encode"
_RAYLIGHT = ".creator.raylight"
SEGMENT_NODE = "MiniMaxH3TimelineSegment"
HOP = 800  # audio samples per latent step (comfy/ldm/minimax/audio_vae.py)
RATE = 32000
_MARK = "_spark_seam_audio"

_answered = False
_state = {"mode": None, "installed": False, "reason": "not attempted",
          "latent_seams": 0, "decoded_seams": 0, "last": ""}
_local = threading.local()


def mode() -> str:
    if _state["mode"] is None:
        wanted = os.environ.get("SPARK_SEAM_AUDIO", "").strip().lower() or "decoded"
        if wanted not in MODES:
            log.warning("SPARK_SEAM_AUDIO=%s is not one of %s; using decoded",
                        wanted, ", ".join(MODES))
            wanted = "decoded"
        _state["mode"] = wanted
    return _state["mode"]


def set_mode(value: str) -> str:
    if value not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    _state["mode"] = value
    log.info("Continuity: blended seams take their sound %s",
             "off the pass's latent" if value == "latent" else "decoded and encoded again")
    return value


def status() -> dict:
    return {**_state, "mode": mode()}


def _encode_module():
    for name, module in list(sys.modules.items()):
        if name.endswith(_ENCODE) and module is not None:
            return module
    for name, module in list(sys.modules.items()):
        if name.endswith(_RAYLIGHT) and module is not None:
            try:
                return importlib.import_module(name[: -len(_RAYLIGHT)] + _ENCODE)
            except Exception:  # noqa: BLE001
                log.exception("Continuity: cannot import its H3 encode module")
                return None
    return None


def _rows(audio_vae, length):
    """Rows core's encode makes of `length` samples (sd.VAE.encode): the crop
    to whole steps (vae_encode_crop_pixels), then the audio VAE's right-pad."""
    if getattr(audio_vae, "crop_input", True):
        length = length // HOP * HOP
    return math.ceil(length / HOP)


def _why_not(enc, audio_vae, compiled, loaded):
    """None when the inherited sound can come off the latent, else the reason."""
    if not getattr(compiled, "continues_audio", False):
        return "no sound seam"
    if int(getattr(compiled, "feather", 1)) <= 1:
        return "classic seam (no latent handed over)"
    if float(getattr(compiled, "seam_restore", 0.0) or 0.0) > 0:
        return "seam restore hands over a latent without sound"
    latent = (loaded.get(enc.PREV_LATENT) or {}).get("latent")
    if latent is None:
        return "no latent handed over (frames road, or the pass was reworked)"
    if not getattr(latent, "is_nested", False):
        return "the handed-over latent carries no sound stream"
    streams = latent.unbind()
    if len(streams) != 2:
        return "the handed-over latent is not a picture+sound pair"
    sound = streams[1]
    if getattr(sound, "ndim", 0) != 4 or int(sound.shape[2]) != 2:
        return f"unexpected sound latent shape {tuple(getattr(sound, 'shape', ()))}"
    audio = (loaded.get(enc.PREV_AUDIO) or {}).get("audio") or {}
    waveform = audio.get("waveform")
    if waveform is None or int(audio.get("sample_rate", 0)) != RATE:
        return "the inherited sound is not 32 kHz"
    if int(getattr(audio_vae, "downscale_ratio", 0) or 0) != HOP \
            or getattr(audio_vae, "spacial_compression_encode", lambda: HOP)() != HOP:
        return "the audio VAE is not H3's 800-sample one"
    rows = _rows(audio_vae, int(waveform.shape[-1]))
    if rows < 1 or rows > int(sound.shape[-1]):
        return f"{rows} steps asked of a {int(sound.shape[-1])}-step sound latent"
    tail = sound[:1, ..., -rows:]
    if not bool(tail.abs().amax() > 0):
        return "the handed-over latent's sound is silent"
    return None


def _slice(enc, audio_vae, loaded):
    sound = loaded[enc.PREV_LATENT]["latent"].unbind()[1]
    rows = _rows(audio_vae, int(loaded[enc.PREV_AUDIO]["audio"]["waveform"].shape[-1]))
    tail = sound[:1, ..., -rows:].clone()
    # Where and how the re-encode would have returned it (sd.VAE.encode).
    device = getattr(audio_vae, "output_device", None)
    dtype_of = getattr(audio_vae, "vae_output_dtype", None)
    if device is not None:
        tail = tail.to(device)
    if callable(dtype_of):
        tail = tail.to(dtype=dtype_of())
    return tail.contiguous()


def _wrap(enc):
    seam_blocks, seam_audio = enc._seam_blocks, enc._seam_audio

    def _seam_blocks(audio_vae, compiled, loaded, frame_count):
        _local.pending = None
        if mode() == "latent" and getattr(compiled, "continues_audio", False):
            try:
                reason = _why_not(enc, audio_vae, compiled, loaded)
                if reason is None:
                    _local.pending = (loaded[enc.PREV_AUDIO]["audio"],
                                      _slice(enc, audio_vae, loaded))
            except Exception as exc:  # noqa: BLE001 - the decoded road is never wrong
                reason = f"check failed: {exc}"
            if reason is not None:
                _state["decoded_seams"] += 1
                _state["last"] = reason
                log.info("[spark] seam sound: decoded and encoded again (%s)", reason)
        try:
            return seam_blocks(audio_vae, compiled, loaded, frame_count)
        finally:
            _local.pending = None

    def _seam_audio(audio_vae, audio, ends_at=None):
        pending = getattr(_local, "pending", None)
        if pending is None or audio is not pending[0]:
            return seam_audio(audio_vae, audio, ends_at)
        _local.pending = None
        tail = pending[1]
        block = {"kind": "audio", "ref_audio_t": int(tail.shape[-1]), "audio_latent": tail}
        if ends_at is not None:
            block[enc.AUDIO_END_KEY] = ends_at
        _state["latent_seams"] += 1
        _state["last"] = f"latent, {int(tail.shape[-1])} steps"
        log.info("[spark] seam sound: %d steps off the pass's latent, not decoded "
                 "and encoded again", int(tail.shape[-1]))
        return block

    _seam_blocks._spark_original = seam_blocks
    _seam_audio._spark_original = seam_audio
    enc._seam_blocks, enc._seam_audio = _seam_blocks, _seam_audio
    setattr(enc, _MARK, True)


def _wrap_fingerprint(segment_cls):
    """The segment's cache key names the mode while it is 'latent'; unchanged when decoded."""
    original = segment_cls.__dict__.get("fingerprint_inputs")
    func = getattr(original, "__func__", None)
    if func is None or getattr(func, _MARK, False):
        return func is not None

    def fingerprint_inputs(cls, *args, **kwargs):
        value = func(cls, *args, **kwargs)
        return value if mode() != "latent" else (value, "spark-seam-audio:latent")

    setattr(fingerprint_inputs, _MARK, True)
    fingerprint_inputs.__wrapped__ = func
    segment_cls.fingerprint_inputs = classmethod(fingerprint_inputs)
    return True


def install() -> bool:
    """Wrap Continuity's seam sound once. Never raises. -> True when in place."""
    global _answered
    if _answered:
        return _state["installed"]
    try:
        import nodes

        enc = _encode_module()
        segment_cls = nodes.NODE_CLASS_MAPPINGS.get(SEGMENT_NODE)
        if enc is None or segment_cls is None:
            _state["reason"] = "Continuity is not loaded"
            return False
        needed = ("_seam_blocks", "_seam_audio", "PREV_LATENT", "PREV_AUDIO", "AUDIO_END_KEY")
        missing = [name for name in needed if not hasattr(enc, name)]
        if missing:
            _answered = True
            _state.update(installed=False, reason="internals moved: " + ", ".join(missing))
            log.warning("Continuity's seam internals moved (%s); seam sound stays decoded",
                        ", ".join(missing))
            return False
        if not getattr(enc, _MARK, False):
            if not _wrap_fingerprint(segment_cls):
                _answered = True
                _state.update(installed=False, reason="the segment node has no fingerprint")
                log.warning("Continuity: the segment node has no fingerprint; seam sound stays decoded")
                return False
            _wrap(enc)
        _answered = True
        _state.update(installed=True, reason="")
        log.info("Continuity: blended seams take their sound %s (SPARK_SEAM_AUDIO)",
                 "off the pass's latent" if mode() == "latent" else "decoded and encoded again")
        return True
    except Exception:  # noqa: BLE001 - never fail a load over this
        log.exception("Continuity: seam sound patch not installed; it stays decoded")
        return False
