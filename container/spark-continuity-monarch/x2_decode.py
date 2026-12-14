"""X2 decode: a Continuity render written at twice the width and height.

The samples are the ones the render already makes. What changes is the decoder:
MiniMax-H3-X2-Detail is the H3 video VAE with a decoder head that emits a 2x2
block of sub-pixels per pixel (the image's h3-packed-decode mod lays them out),
so the same latent decodes to a picture at twice the size. Nothing is sampled
at the larger size, and the encoder is the stock one.

Chosen per render, in the resolution popup (web/x2_decode.js), which adds
``"spark_x2": true`` to the Creator's blob in the queued prompt. Without that
key none of this runs: every wrapper below passes straight through, and the
Reel's cache key is what it was.

With it:

* The Reel decodes the pass with the VAE the render picked, as always, and
  writes that spill (the face pass reads it). Then it decodes the same samples
  with the X2 VAE, trims the same blended frames, and writes a second spill.
* The face pass runs as it always does, at the stock size: the same detection,
  crops, strengths, canvas and sampling. Each window it samples is also decoded
  with the X2 VAE, and composited onto the X2 spill with the same boxes and the
  same masks (built on the stock canvas and sampled into the larger frame, so
  the blend covers the same part of the picture).
* Save and the per-pass takes write the X2 spill in place of the stock one.

Both decodes go through the cluster's split decode: the Workers load the X2
file by name, so every Spark needs it in models/vae (recipe vae_h3_x2_detail).

Refused before anything samples: the pass rewriters that would have to learn
the larger size (motion fix, guide LoRA, neural, ReDetail, screens, hires
refine), supplied clips, image renders and LTX. Picking the X2 file as the
render's own VAE is refused on every render, X2 or not: that decodes every
pass, the face crops included, at twice the size. Pick the stock VAE and the
X2 option.
"""
from __future__ import annotations

import collections
import functools
import json
import logging
import os
import sys
import threading
import time
import warnings

log = logging.getLogger("spark.x2_decode")

X2_FILE = os.environ.get("SPARK_X2_VAE", "MiniMax-H3-X2-Detail-v1.safetensors")
FLAG = "spark_x2"
SCALE = 2
_MARK = "_spark_x2"

CREATOR_NODES = {"MiniMaxH3Creator": "creator_data", "MiniMaxH3Timeline": "timeline_data"}
REEL_NODE = "MiniMaxH3Reel"
FACE_NODE = "MiniMaxH3FacePass"
# Nodes that rewrite a pass at the stock size, or bring in one that was never
# decoded here. With X2 on they would leave a part the X2 spill does not match.
REFUSED = {
    "MiniMaxH3MotionFix": "motion fix",
    "MiniMaxH3GuidePass": "the guide-LoRA pass",
    "ContinuityNeuralPass": "the neural pass",
    "MiniMaxReDetailPass": "ReDetail",
    "ContinuityScreenPass": "screens",
    "ContinuityScreenStill": "screens",
    "MiniMaxH3RefinePass": "the hires refine pass",
    "MiniMaxH3ClipReel": "a supplied clip",
    "MiniMaxH3SaveImage": "a still image",
    "MiniMaxLTX25Segment": "LTX",
}

_lock = threading.Lock()
_job = {"x2": False, "started": 0.0}
_vae = {"value": None}
# Stock spill frames_path -> its X2 spill spec. Bounded; looked up when a pass is
# written out, which can be in a later prompt that hit the cache for the decode.
_spills: collections.OrderedDict = collections.OrderedDict()
_SPILLS_KEPT = 512
_face = threading.local()
_state = {"installed": False, "reason": "not attempted", "renders": 0, "last": ""}


class X2DecodeError(ValueError):
    pass


# --- what the render asked for ----------------------------------------------

def requested(blob) -> bool:
    if not isinstance(blob, str) or FLAG not in blob:
        return False
    try:
        data = json.loads(blob)
    except Exception:  # noqa: BLE001 - Continuity reports a bad blob itself
        return False
    return isinstance(data, dict) and data.get(FLAG) is True


def available() -> bool:
    try:
        import folder_paths

        return folder_paths.get_full_path("vae", X2_FILE) is not None
    except Exception:  # noqa: BLE001
        return False


def status() -> dict:
    return {"file": X2_FILE, "available": available(), "recipe": "vae_h3_x2_detail", **_state}


def _x2_vae():
    if _vae["value"] is None:
        import nodes

        if not available():
            raise X2DecodeError(
                f"X2 decode needs {X2_FILE} in models/vae on every Spark "
                f"(./spark-comfyui.sh recipe install vae_h3_x2_detail, then "
                f"./spark-comfyui.sh cluster models sync MiniMax-H3-X2-Detail-v1)")
        vae = nodes.VAELoader().load_vae(X2_FILE)[0]
        model = getattr(vae, "first_stage_model", None)
        decoder = getattr(model, "decoder", None)
        channels = int(getattr(decoder, "out_channels", 3))
        if channels != 3 * SCALE * SCALE or not hasattr(model, "unpack_output"):
            raise X2DecodeError(
                f"{X2_FILE} decodes {channels} channels per pixel in this image; X2 decode "
                f"needs a 2x2 sub-pixel head ({3 * SCALE * SCALE}) and the h3-packed-decode mod")
        _vae["value"] = vae
    return _vae["value"]


def _remember(stock: dict, x2: dict):
    with _lock:
        _spills[stock["frames_path"]] = x2
        _spills.move_to_end(stock["frames_path"])
        while len(_spills) > _SPILLS_KEPT:
            _spills.popitem(last=False)


def _x2_of(stock):
    if not isinstance(stock, dict) or "frames_path" not in stock:
        return None
    with _lock:
        spec = _spills.get(stock["frames_path"])
    if spec is None or not os.path.exists(spec["frames_path"]):
        return None
    return spec


def _decode_x2(samples):
    """Packed IMAGE [T, H, W, 3*SCALE*SCALE] of a latent dict, through the split
    decode: the sub-pixel blocks as the decoder finished them, in 8 bits
    (`packed_bytes`, h3-packed-decode: each part converted on the device as
    Continuity converts frames). A decode that left the chunked path (tiled
    fallback) comes back as float blocks; `_gpu_chunks` takes either.

    On the driver Spark, host pages for a 2x pass come from direct reclaim while
    the sampling actor's model is resident (free memory 2-4 GiB, measured): the
    float picture unpacked on the host cost 87 s of one render's two X2 decodes,
    and the float blocks crossing from the device into the canvas 67 s. In 8
    bits, packed, the canvas is a quarter of that and nothing else is full-size."""
    import nodes

    _release_model_cache()
    vae = _x2_vae()
    model = vae.first_stage_model
    model.packed_bytes = True
    try:
        return nodes.VAEDecode().decode(vae, samples)[0]
    finally:
        model.packed_bytes = False


# Folders whose files are done with by the time a pass decodes: the text encoder
# ran at the start of the prompt (its result is cached), the sampling model was
# copied into the rank's resident slab when it loaded, and the LoRAs were patched
# into it. Their pages stay in
# the page cache, and on the driver Spark that cache is what an X2 decode's
# memory has to come from: 2 GiB free, ~40 GiB of file cache, the kernel freeing
# it a page at a time inside the decode (direct reclaim, measured).
_RELEASE_FOLDERS = ("text_encoders", "clip", "diffusion_models", "unet", "loras")


def _meminfo_gib(field):
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) / 1048576
    except OSError:
        pass
    return float("nan")


def _drop_cache(path):
    """POSIX_FADV_DONTNEED on one file. -> True when advised."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def _old_spills():
    """Continuity's spill files that no part of this render has written or read.

    Spills live in ComfyUI's temp until `spill.prune` ages them out (12 hours),
    and their pages stay cached after the render that wrote them: a 2x pass is
    several GB. Every read of a spill touches its stamp (`spill._touch`), so a
    file stamped before this render's Creator ran is one this render has not
    used. Dropping a file that turns out to be in play anyway costs a read from
    the disk, nothing more."""
    import folder_paths

    started = _job.get("started") or 0.0
    root = os.path.join(folder_paths.get_temp_directory(), "minimax_passes")
    try:
        entries = list(os.scandir(root))
    except OSError:
        return []
    out = []
    for entry in entries:
        try:
            if entry.is_file() and entry.stat().st_mtime < started:
                out.append(entry.path)
        except OSError:
            continue
    return out


def _release_model_cache():
    """Drop the page cache of the model files above, and of the spill files of
    earlier renders, in one go, before an X2 decode. POSIX_FADV_DONTNEED drops
    only clean, unmapped pages: a file any process still maps keeps its pages,
    and nothing is lost - a later read comes from the disk. The VAE files are
    left alone (they decode next), and so are this render's own spills."""
    import folder_paths

    clock, before, files = _Clock(), _meminfo_gib("MemFree"), 0
    seen = set()
    for name in _RELEASE_FOLDERS:
        try:
            roots = folder_paths.get_folder_paths(name)
        except Exception:
            continue
        for root in roots:
            for dirpath, _dirs, names in os.walk(root, followlinks=True):
                for filename in names:
                    path = os.path.realpath(os.path.join(dirpath, filename))
                    if path in seen:
                        continue
                    seen.add(path)
                    files += _drop_cache(path)
    spills = 0
    for path in _old_spills():
        spills += _drop_cache(path)
    after = _meminfo_gib("MemFree")
    log.info("Continuity: X2 decode: released the page cache of %d model files (text "
             "encoders, diffusion models, LoRAs) and %d earlier spill files in %.2f s: "
             "free memory %.1f -> %.1f GiB", files, spills, clock.lap(), before, after)


def _unpacked_shape(images):
    """(T, H, W) of the picture a packed X2 IMAGE holds."""
    return int(images.shape[0]), SCALE * int(images.shape[1]), SCALE * int(images.shape[2])


# Every full-size conversion runs on the GPU a chunk of frames at a time: a 2x
# pass is 9 GB of float32 on the host, and whole-tensor arithmetic on it there
# cost 97 s where the stock path, chunked, spends a few.
CHUNK = 16


def _device():
    import comfy.model_management

    return comfy.model_management.get_torch_device()


def _gpu_chunks(images, device):
    """[n, 2H, 2W, 3] picture chunks of a packed X2 IMAGE (8-bit or float, as it
    came), on the device, in play order.

    A decoded batch is a channel-last view of planar memory (VAE.decode's
    movedim). A chunk of it is not contiguous, and copying it to the device
    would gather it on the host first; each sub-pixel plane's frame range is
    contiguous, so the planes cross one by one. On the device they go through
    the same `F.pixel_shuffle` as the model's `unpack_output`, which only moves
    values: the picture is the one the host unpack made, value for value.
    """
    import torch
    import torch.nn.functional as F

    channels = int(images.shape[-1])
    if channels != 3 * SCALE * SCALE:
        raise X2DecodeError(f"the X2 decode came back with {channels} channels per pixel, "
                            f"not {3 * SCALE * SCALE} sub-pixel blocks")
    planar = images.permute(3, 0, 1, 2)                   # [C, T, H, W]
    by_plane = all(planar[c].is_contiguous() for c in range(channels))
    for start in range(0, int(images.shape[0]), CHUNK):
        stop = start + CHUNK
        if by_plane:
            packed = torch.stack([planar[c, start:stop].to(device, non_blocking=True)
                                  for c in range(channels)], dim=1)       # [n, C, H, W]
        else:
            packed = images[start:stop].to(device, non_blocking=True).permute(0, 3, 1, 2)
        yield F.pixel_shuffle(packed, SCALE).permute(0, 2, 3, 1)      # [n, 2H, 2W, 3]


def _to_u8(images, device):
    """A packed X2 IMAGE batch -> host uint8 picture, converted on the device. Same arithmetic
    as Continuity's `(out * 255).clamp(0, 255).byte()`.

    The host array is written by the CPU before the device copies into it: on
    GB10 a device-to-host copy into pages the CPU has not touched runs at about
    0.13 GB/s, into touched pages at about 52 GB/s (measured)."""
    import torch

    out = torch.empty(_unpacked_shape(images) + (3,), dtype=torch.uint8)
    out.zero_()
    for start, chunk in zip(range(0, int(images.shape[0]), CHUNK), _gpu_chunks(images, device)):
        out[start:start + int(chunk.shape[0])].copy_(_bytes(chunk))
    return out


def _bytes(block):
    """A picture block in 8 bits: as it is when the decode wrote 8 bits, else
    Continuity's `(x * 255).clamp(0, 255).byte()` on the block's device."""
    import torch

    if block.dtype == torch.uint8:
        return block
    return (block * 255).clamp_(0, 255).byte()


class _Bytes8:
    """One block for Continuity's spill writer, already 8-bit on the host.

    `spill.rewrite` turns a block into bytes with
    `(block * 255).clamp(0, 255).byte().cpu().numpy().tobytes()`. Given a device
    block, that `.cpu()` lands in fresh host pages, which on GB10 is the slow
    device-to-host path. This block ran the same arithmetic on the device
    (byte-identical to the host's) and was copied into a pre-touched host
    buffer; each step of the writer's expression hands it on as it is, in that
    order, and anything else is refused rather than guessed at."""

    _STEPS = ("mul", "clamp", "byte", "cpu", "numpy")

    def __init__(self, host):
        self._host, self._step = host, 0
        self.shape = tuple(host.shape)

    def _next(self, step):
        if self._step >= len(self._STEPS) or self._STEPS[self._step] != step:
            raise X2DecodeError("X2 decode: Continuity's spill writer no longer converts blocks "
                                "as `(block * 255).clamp(0, 255).byte().cpu().numpy()`; "
                                "the X2 write needs an update")
        self._step += 1
        return self

    def __mul__(self, scale):
        if scale != 255:
            raise X2DecodeError(f"X2 decode: the spill writer scaled a block by {scale!r}, not 255")
        return self._next("mul")

    def clamp(self, low, high):
        if (low, high) != (0, 255):
            raise X2DecodeError(f"X2 decode: the spill writer clamped a block to {low!r}..{high!r}")
        return self._next("clamp")

    def byte(self):
        return self._next("byte")

    def cpu(self):
        return self._next("cpu")

    def numpy(self):
        self._next("numpy")
        return self._host.numpy()


class _HostBlocks:
    """Device IMAGE blocks -> `_Bytes8` blocks through one reused, pre-touched
    host buffer. The writer copies each block's bytes out before it asks for the
    next one, so a single buffer serves the whole pass."""

    def __init__(self):
        self._buffer = None
        self.seconds = 0.0  # 8-bit on the device + the copy back

    def __call__(self, blocks):
        import torch

        for block in blocks:
            started = time.perf_counter()
            n = int(block.shape[0])
            shape = (n, int(block.shape[1]), int(block.shape[2]), int(block.shape[3]))
            if (self._buffer is None or int(self._buffer.shape[0]) < n
                    or tuple(self._buffer.shape[1:]) != shape[1:]):
                self._buffer = torch.empty(shape, dtype=torch.uint8)
                self._buffer.zero_()
            host = self._buffer[:n]
            host.copy_(_bytes(block))  # synchronous: done on return
            self.seconds += time.perf_counter() - started
            yield _Bytes8(host)
        self._buffer = None


class _Clock:
    def __init__(self):
        self.t = time.perf_counter()

    def lap(self):
        now = time.perf_counter()
        spent, self.t = now - self.t, now
        return spent


# --- the queued prompt: the node's choice into its blob ------------------------

def on_prompt(json_data):
    """Add ``spark_x2`` to the blob of each Continuity node whose saved workflow
    properties carry it. Server-side because the browser's ``api.queuePrompt``
    is wrapped by other packs, and one of them (ComfyUI-Distributed) calls a
    reference it took at page load, past any wrapper installed after it. Nodes
    without the property, and prompts without a workflow, are left as sent."""
    try:
        prompt = json_data.get("prompt")
        workflow = ((json_data.get("extra_data") or {}).get("extra_pnginfo") or {}).get("workflow")
        if not isinstance(prompt, dict) or not isinstance(workflow, dict):
            return json_data
        for node in workflow.get("nodes") or []:
            if not isinstance(node, dict) or (node.get("properties") or {}).get(FLAG) is not True:
                continue
            entry = prompt.get(str(node.get("id")))
            field = CREATOR_NODES.get((entry or {}).get("class_type"))
            blob = ((entry or {}).get("inputs") or {}).get(field) if field else None
            if not isinstance(blob, str):
                continue
            data = json.loads(blob)
            if isinstance(data, dict) and data.get(FLAG) is not True:
                data[FLAG] = True
                entry["inputs"][field] = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
                log.info("Continuity: X2 decode picked on node %s", node.get("id"))
    except Exception:  # noqa: BLE001 - never fail a prompt over this
        log.exception("Continuity: X2 decode: could not read the queued workflow")
    return json_data


# --- Creator: read the flag, refuse what X2 cannot follow --------------------

def _check_expansion(expand, x2):
    if not isinstance(expand, dict):
        return
    classes = {}
    for node in expand.values():
        if not isinstance(node, dict):
            continue
        cls = node.get("class_type")
        classes[cls] = node
        inputs = node.get("inputs") or {}
        if cls == "VAELoader" and inputs.get("vae_name") == X2_FILE:
            raise X2DecodeError(
                f"{X2_FILE} is picked as this render's VAE. Pick the stock "
                f"minimax_h3_video_vae_fp16 there, and choose X2 decode in the "
                f"resolution popup for a render at twice the size.")
    if not x2:
        return
    found = sorted({label for cls, label in REFUSED.items() if cls in classes})
    if found:
        raise X2DecodeError("X2 decode does not work with " + ", ".join(found)
                            + " yet. Turn X2 decode off in the resolution popup, "
                            "or turn those off.")
    if REEL_NODE not in classes:
        raise X2DecodeError("X2 decode is for H3 video renders; this render has no decoded pass")


def _wrap_creator(cls, field):
    original = cls.__dict__.get("execute")
    func = getattr(original, "__func__", None)
    if func is None or getattr(func, _MARK, False):
        return func is not None

    @functools.wraps(func)
    def execute(klass, *args, **kwargs):
        blob = kwargs.get(field, args[0] if args else None)
        x2 = requested(blob)
        _job["x2"] = x2
        _job["started"] = time.time()
        if not x2:
            _vae["value"] = None  # 5 GB back, the moment a render does not want it
        out = func(klass, *args, **kwargs)
        _check_expansion(getattr(out, "expand", None), x2)
        if x2:
            _state["renders"] += 1
            log.info("Continuity: X2 decode on for this render (%s)", X2_FILE)
        return out

    setattr(execute, _MARK, True)
    cls.execute = classmethod(execute)
    return True


# --- Reel: the second decode ---------------------------------------------------

def _wrap_reel(cls):
    original = cls.__dict__.get("execute")
    func = getattr(original, "__func__", None)
    if func is None or getattr(func, _MARK, False):
        return func is not None

    @functools.wraps(func)
    def execute(klass, samples, vae, audio_vae, fps, head=0, tail=0, reel=None):
        out = func(klass, samples, vae, audio_vae, fps, head=head, tail=tail, reel=reel)
        if not _job["x2"]:
            return out
        stock = out.args[1]
        clock = _Clock()
        images = _decode_x2(samples)
        decoded = clock.lap()
        head_n, tail_n = max(0, int(head)), max(0, int(tail))
        if head_n or tail_n:
            images = images[head_n:images.shape[0] - tail_n] if tail_n else images[head_n:]
        want = (int(stock["frames"]), SCALE * int(stock["height"]), SCALE * int(stock["width"]))
        got = _unpacked_shape(images)
        if got != want:
            raise X2DecodeError(f"the X2 decode came back {got[2]}x{got[1]}x{got[0]} frames "
                                f"where {want[2]}x{want[1]}x{want[0]} was due")
        spill = _module(".creator.spill")
        # `rewrite` streams the blocks it is given: device chunks are converted to
        # 8-bit on the device and copied back into one pre-touched host buffer.
        # The sound stays the stock spill's file.
        shell = {"frames": want[0], "width": want[2], "height": want[1], "fps": float(fps),
                 **{k: stock[k] for k in ("audio_path", "channels", "samples", "rate") if k in stock}}
        host = _HostBlocks()
        x2 = spill.rewrite(shell, host(_gpu_chunks(images, _device())), geometry=(want[2], want[1]))
        del images
        written = clock.lap()
        _remember(stock, x2)
        _state["last"] = f"pass {stock['width']}x{stock['height']} -> {x2['width']}x{x2['height']}"
        log.info("Continuity: X2 decode %s: decode %.1f s, write %.1f s (8-bit on the GPU and "
                 "back %.1f s)", _state["last"], decoded, written, host.seconds)
        return out

    def fingerprint_inputs(klass, *args, **kwargs):
        # False is what a node without a fingerprint contributes: the stock key.
        return "spark-x2" if _job["x2"] else False

    setattr(execute, _MARK, True)
    cls.execute = classmethod(execute)
    if "fingerprint_inputs" not in cls.__dict__:
        cls.fingerprint_inputs = classmethod(fingerprint_inputs)
    return True


# --- Face pass: the same windows, decoded and pasted at X2 --------------------

class _Decoder:
    def __init__(self, real, sink):
        self._real, self._sink = real, sink

    def decode(self, vae, samples):
        out = self._real().decode(vae, samples)
        clock = _Clock()
        x2 = _decode_x2(samples)
        decoded = clock.lap()
        self._sink.append(_to_u8(x2, _device()))
        del x2
        log.info("Continuity: X2 decode face window %dx%d: decode %.1f s, 8-bit %.1f s",
                 int(self._sink[-1].shape[2]), int(self._sink[-1].shape[1]), decoded, clock.lap())
        return out


class _Nodes:
    """`nodes` for one face window: VAEDecode decodes twice, the rest is `nodes`."""

    def __init__(self, real, sink):
        self._real, self._sink = real, sink

    def VAEDecode(self):  # noqa: N802 - the name `_window` calls
        return _Decoder(self._real.VAEDecode, self._sink)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _composite_x2(facepass, base, refined, boxes, face_rects, weights, device, size):
    """`facepass._composite` onto an X2 frame: the same boxes and stock-canvas masks."""
    import torch
    import torch.nn.functional as F

    width, height, canvas_w, canvas_h = size
    count, out_h, out_w = base.shape[0], base.shape[1], base.shape[2]
    base = base.to(device)
    patch = refined.to(device).movedim(-1, 1).float().div_(255.0)
    theta = torch.zeros((count, 2, 3), dtype=torch.float32, device=device)
    masks = []
    for index in range(count):
        x, y, box_w, box_h = boxes[index]
        theta[index, 0, 0] = width / box_w
        theta[index, 0, 2] = (width - 2.0 * x) / box_w - 1.0
        theta[index, 1, 1] = height / box_h
        theta[index, 1, 2] = (height - 2.0 * y) / box_h - 1.0
        masks.append(facepass._paste_mask(
            face_rects[index], canvas_w, canvas_h,
            facepass.faces.feather_in_canvas(box_h, canvas_h), device))
    grid = F.affine_grid(theta, (count, 3, out_h, out_w), align_corners=False)
    warped = F.grid_sample(patch, grid, mode="bilinear",
                           padding_mode="zeros", align_corners=False).movedim(1, -1)
    mask = F.grid_sample(torch.cat(masks, dim=0), grid, mode="bilinear",
                         padding_mode="zeros", align_corners=False).movedim(1, -1).clamp(0, 1)
    total = mask.sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    base_mean = (base * mask).sum(dim=(1, 2), keepdim=True) / total
    patch_mean = (warped * mask).sum(dim=(1, 2), keepdim=True) / total
    base_sd = (((base - base_mean) ** 2 * mask).sum(dim=(1, 2), keepdim=True)
               / total).sqrt().clamp_min(1e-6)
    patch_sd = (((warped - patch_mean) ** 2 * mask).sum(dim=(1, 2), keepdim=True)
                / total).sqrt().clamp_min(1e-6)
    warped = ((warped - patch_mean) * (base_sd / patch_sd) + base_mean).clamp(0, 1)
    opacity = mask * torch.tensor(weights, dtype=torch.float32, device=device).view(-1, 1, 1, 1)
    return ((1.0 - opacity) * base + opacity * warped).clamp(0, 1)


def _blocks_x2(facepass, ctx, refined, spans, blend, crops, face_rects, confidence, device):
    import numpy as np
    import torch
    import comfy.model_management

    spill = _module(".creator.spill")
    frames = spill.open_frames(ctx["x2_source"])
    stock = ctx["source"]
    canvas_h, canvas_w = int(refined[0].shape[1]), int(refined[0].shape[2])
    size = (int(stock["width"]), int(stock["height"]), canvas_w, canvas_h)
    chunk = int(getattr(facepass, "WARP_CHUNK", 8))
    count = int(frames.shape[0])
    for base in range(0, count, chunk):
        comfy.model_management.throw_exception_if_processing_interrupted()
        stop = min(base + chunk, count)
        # 8-bit to the device, float there; the block leaves on the device and is
        # converted to 8-bit there too (_HostBlocks).
        with warnings.catch_warnings():
            # read-only memmap: read straight to the device, never written through
            warnings.simplefilter("ignore", UserWarning)
            raw = torch.from_numpy(np.asarray(frames[base:stop]))
        block = raw.to(device).float().div_(255.0)
        for window, (start, end) in enumerate(spans):
            low, high = max(base, start), min(stop, end)
            if low >= high:
                continue
            weights = [confidence[i] * blend[window][i - start] for i in range(low, high)]
            if not any(weights):
                continue
            piece = _composite_x2(
                facepass, block[low - base:high - base],
                ctx["refined"][window][low - start:high - start],
                crops[low:high], face_rects[low:high], weights, device, size)
            block[low - base:high - base] = piece
        yield block


def _wrap_face(cls, facepass):
    names = ("execute", "_window", "_blocks")
    funcs = {name: getattr(cls.__dict__.get(name), "__func__", None) for name in names}
    if any(func is None for func in funcs.values()):
        return False
    if getattr(funcs["execute"], _MARK, False):
        return True

    @functools.wraps(funcs["execute"])
    def execute(klass, *args, **kwargs):
        source = kwargs.get("source")
        x2_source = _x2_of(source) if _job["x2"] else None
        if _job["x2"] and x2_source is None:
            raise X2DecodeError("X2 decode: this pass has no X2 decode to repair the faces on")
        if x2_source is None:
            return funcs["execute"](klass, *args, **kwargs)
        ctx = {"source": source, "x2_source": x2_source, "refined": [], "written": None}
        _face.ctx = ctx
        try:
            out = funcs["execute"](klass, *args, **kwargs)
        finally:
            _face.ctx = None
        written = out.args[1]
        if written is source:
            return out  # no face found: the pass, and its X2 spill, as they were
        if ctx["written"] is None:
            raise X2DecodeError("X2 decode: the face pass wrote its pass without the X2 one")
        _remember(written, ctx["written"])
        return out

    @functools.wraps(funcs["_window"])
    def _window(klass, *args, **kwargs):
        ctx = getattr(_face, "ctx", None)
        if ctx is None:
            return funcs["_window"](klass, *args, **kwargs)
        args = list(args)
        # (span, frames, crops, strengths, source, model, positive, negative, vae,
        #  audio_vae, width, height, seed, steps, cfg, sampler_name, scheduler,
        #  denoise, nodes, empty_av_latent, encode_ref_audio)
        if len(args) > 18:
            args[18] = _Nodes(args[18], ctx["refined"])
        elif "nodes" in kwargs:
            kwargs["nodes"] = _Nodes(kwargs["nodes"], ctx["refined"])
        else:
            raise X2DecodeError("X2 decode: the face pass's window no longer takes `nodes`")
        before = len(ctx["refined"])
        out = funcs["_window"](klass, *args, **kwargs)
        if len(ctx["refined"]) != before + 1:
            raise X2DecodeError("X2 decode: a face window decoded without its X2 decode")
        return out

    @functools.wraps(funcs["_blocks"])
    def _blocks(klass, frames, refined, spans, blend, crops, face_rects, confidence, device):
        ctx = getattr(_face, "ctx", None)
        if ctx is not None:
            if len(ctx["refined"]) != len(refined):
                raise X2DecodeError("X2 decode: face windows and X2 face windows disagree")
            spill = _module(".creator.spill")
            clock = _Clock()
            host = _HostBlocks()
            ctx["written"] = spill.rewrite(ctx["x2_source"], host(_blocks_x2(
                facepass, ctx, refined, spans, blend, crops, face_rects, confidence, device)))
            ctx["refined"] = []
            log.info("Continuity: X2 face paste + write %dx%d: %.1f s (8-bit on the GPU and "
                     "back %.1f s)", ctx["written"]["width"], ctx["written"]["height"],
                     clock.lap(), host.seconds)
        return funcs["_blocks"](klass, frames, refined, spans, blend, crops, face_rects,
                                confidence, device)

    setattr(execute, _MARK, True)
    cls.execute = classmethod(execute)
    cls._window = classmethod(_window)
    cls._blocks = classmethod(_blocks)
    return True


# --- Save and takes: write the X2 spill ----------------------------------------

def _wrap_mux(mux):
    current = getattr(mux, "write", None)
    if current is None:
        return False
    if getattr(current, _MARK, False):
        return True

    @functools.wraps(current)
    def write(path, parts, *args, **kwargs):
        if _job["x2"] and isinstance(parts, list):
            swapped = []
            for part in parts:
                x2 = _x2_of(part.get("pass")) if isinstance(part, dict) else None
                if x2 is None:
                    log.warning("Continuity: X2 decode: part %d of %s has no X2 decode; "
                                "the file is written at the stock size", len(swapped) + 1,
                                os.path.basename(str(path)))
                    swapped = None
                    break
                swapped.append({**part, "pass": x2})
            if swapped is not None:
                parts = swapped
            clock = _Clock()
            result = current(path, parts, *args, **kwargs)
            log.info("Continuity: X2 decode: %s written in %.1f s", os.path.basename(str(path)),
                     clock.lap())
            return result
        return current(path, parts, *args, **kwargs)

    setattr(write, _MARK, True)
    mux.write = write
    return True


# --- install -------------------------------------------------------------------

def _module(suffix):
    for name, module in list(sys.modules.items()):
        if module is not None and name.endswith(suffix):
            return module
    return None


def install() -> bool:
    """Wrap Continuity once it is loaded. Never raises. -> True when in place."""
    if _state["installed"]:
        return True
    try:
        import nodes

        mapping = nodes.NODE_CLASS_MAPPINGS
        facepass = _module(".creator.families.h3.facepass")
        muxes = [module for name, module in list(sys.modules.items())
                 if module is not None and name.endswith(".creator.mux")]
        if facepass is None or not muxes or REEL_NODE not in mapping or FACE_NODE not in mapping:
            _state["reason"] = "Continuity is not loaded"
            return False
        missing = [name for name in ("_paste_mask", "faces") if not hasattr(facepass, name)]
        if missing:
            _state["reason"] = "face pass internals moved: " + ", ".join(missing)
            log.warning("Continuity: X2 decode not installed (%s)", _state["reason"])
            return False
        ok = all(_wrap_creator(mapping[node], field)
                 for node, field in CREATOR_NODES.items() if node in mapping)
        ok = _wrap_reel(mapping[REEL_NODE]) and ok
        ok = _wrap_face(mapping[FACE_NODE], facepass) and ok
        ok = all([_wrap_mux(mux) for mux in muxes]) and ok
        _state.update(installed=ok, reason="" if ok else "a Continuity node moved")
        if ok:
            log.info("Continuity: X2 decode available per render (%s %s)", X2_FILE,
                     "present" if available() else "not in models/vae")
        return ok
    except Exception:  # noqa: BLE001 - never fail a load over this
        log.exception("Continuity: X2 decode not installed")
        return False
