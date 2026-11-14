"""Make room on the driver Spark automatically, when memory is short.

The driver Spark holds this ComfyUI and the cluster's rank 0. Between them
they keep a lot resident from job to job: ComfyUI the models its local passes
used, rank 0 the diffusion model it last sampled. Nothing gives that back on
its own, so a later job is refused for capacity (dgx-monarch's preflights) or,
for a pass that samples here, runs the host out of memory.

What this does, in this order, and only when memory is short:

1. Unload ComfyUI's models here (what ComfyUI's own "Unload models" does) and
   empty the allocator cache.
2. Reset the cluster ranks (dgx-monarch's recycle, the DGX Monarch panel's
   button): every rank returns its model and allocator pool to the OS. The
   next cluster sample brings the ranks up again and loads what it needs.
   Never while this ComfyUI is inside a cluster sample.

Where "short" is decided:

- dgx-monarch refuses at a capacity boundary (the loader's footprint preflight
  or a sample's activation preflight): clean up, then ask it once more. A second
  refusal is the job's real answer and is raised as usual.
- ComfyUI loads models on this Spark: the models it is loading plus the
  sampling memory ComfyUI itself estimates, against MemAvailable minus
  dgx-monarch's own reserve.

At the start of every job, the text-encoder and VAE caches drop whatever the
previous job did not use, so they hold at most two jobs' entries.

SPARK_MEMORY_GUARD=0 turns all of it off.
"""

from __future__ import annotations

import functools
import gc
import logging
import os
import re
import threading

log = logging.getLogger("spark.memory_guard")

GIB = 2 ** 30
_DEFAULT_RESERVE = 5 * GIB      # dgx-monarch's driver reserve, if it cannot be read
_state = threading.local()      # .sampling: inside a cluster sample on this thread
_installed = {"loader": False, "load_models_gpu": False, "executor": False}
STATS = {"jobs": 0, "driver_frees": 0, "recycles": 0, "retries": 0, "retries_ok": 0}

# Bumped at the start of every job; the caches stamp entries with it.
GENERATION = 0


def enabled():
    return os.environ.get("SPARK_MEMORY_GUARD", "1").strip().lower() not in (
        "0", "false", "no", "off")


def mem_available():
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _reserve():
    try:
        from dgx_monarch import driver_footprint

        return int(driver_footprint.reserve_bytes(None))
    except Exception:
        return _DEFAULT_RESERVE


def _gib(value):
    return "?" if value is None else f"{value / GIB:.1f} GiB"


class sampling:
    """Marks a cluster sample on this thread: no recycle may run inside it."""

    def __enter__(self):
        self._prev = getattr(_state, "sampling", False)
        _state.sampling = True
        return self

    def __exit__(self, *exc):
        _state.sampling = self._prev
        return False


def free_driver(reason):
    """Unload ComfyUI's models on this Spark. Returns the bytes it gave back."""
    import comfy.model_management as mm

    before = mem_available()
    try:
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()
    except Exception as exc:
        log.warning("memory guard: could not unload this ComfyUI's models: %r", exc)
        return 0
    after = mem_available()
    STATS["driver_frees"] += 1
    freed = (after - before) if before is not None and after is not None else 0
    log.info("memory guard (%s): unloaded this ComfyUI's models, %s freed, %s available",
             reason, _gib(freed), _gib(after))
    return freed


def recycle_cluster(reason):
    """Reset the cluster ranks so they return their memory. True when done."""
    if getattr(_state, "sampling", False):
        log.info("memory guard (%s): inside a cluster sample, ranks left alone", reason)
        return False
    try:
        from dgx_monarch.mesh import _MESH_LOCK, _MESHES
        from dgx_monarch.nodes import recycle_drain
    except Exception:
        return False
    with _MESH_LOCK:
        handle = next(iter(_MESHES.values()), None)
    if handle is None:
        return False
    before = mem_available()
    try:
        outcome = handle.recycle_detailed()
    except Exception:
        log.exception("memory guard (%s): the cluster reset failed", reason)
        return False
    if not outcome.ok:
        log.warning("memory guard (%s): the cluster was not reset (%s: %s)",
                    reason, outcome.status.value, outcome.detail)
        return False
    # As the /dgxm/recycle route does: a new fleet holds none of the old weights.
    recycle_drain.drop_residency_memos()
    after = mem_available()
    STATS["recycles"] += 1
    log.info("memory guard (%s): reset the cluster ranks, %s freed here, %s available",
             reason, _gib((after - before) if before is not None and after is not None else 0),
             _gib(after))
    return True


def make_room(reason, need=None):
    """Free memory step by step until `need` bytes are available (or all steps
    ran when no need is given). True when anything was freed."""
    did = free_driver(reason) > 0
    available = mem_available()
    if need is not None and available is not None and available >= need:
        return did
    return recycle_cluster(reason) or did


# --- the three hook points -------------------------------------------------

def _wrap_loader_preflight():
    """Retry dgx-monarch's loader footprint preflight once after a clean-up."""
    try:
        from dgx_monarch import mesh_safety
        from dgx_monarch.nodes import loader_preflight
    except Exception:
        return False
    original = loader_preflight.preflight_loader_footprint
    if getattr(original, "_spark_guarded", False):
        return True

    @functools.wraps(original)
    def preflight_loader_footprint(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except mesh_safety.StockLoadCapacityError as exc:
            if not enabled():
                raise
            log.warning("memory guard: dgx-monarch refused the load for memory; "
                        "cleaning up and asking again (%s)", _label(exc))
            STATS["retries"] += 1
            make_room("loader preflight")
            result = original(*args, **kwargs)
            STATS["retries_ok"] += 1
            return result

    preflight_loader_footprint._spark_guarded = True
    loader_preflight.preflight_loader_footprint = preflight_loader_footprint
    return True


def guard_cluster_sample(run):
    """Run a cluster sample; on a capacity refusal, clean up and run it once more.

    Only the driver's models are freed between the attempts: the ranks are
    about to sample, and the sample's own placement handles them.
    """
    with sampling():
        try:
            return run()
        except Exception as exc:
            capacity = _capacity_error(exc)
            if capacity is None or not enabled():
                raise
            log.warning("memory guard: dgx-monarch refused the sample for memory; "
                        "cleaning up and asking again (%s)", _label(capacity))
    STATS["retries"] += 1
    # Outside the sampling mark: the refusal landed before the sample started.
    make_room("sample preflight")
    with sampling():
        result = run()
    STATS["retries_ok"] += 1
    return result


def _label(exc):
    found = re.search(r"guard=([\w.-]+)", str(exc))
    return found.group(1) if found else type(exc).__name__


def _capacity_error(exc):
    try:
        from dgx_monarch import mesh_safety
    except Exception:
        return None
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, mesh_safety.StockLoadCapacityError):
            return exc
        exc = exc.__cause__ or exc.__context__
    return None


def _wrap_load_models_gpu():
    """Before ComfyUI loads models here, make sure they and their sampling fit."""
    import comfy.model_management as mm

    original = mm.load_models_gpu
    if getattr(original, "_spark_guarded", False):
        return True

    @functools.wraps(original)
    def load_models_gpu(models, memory_required=0, *args, **kwargs):
        if enabled() and not getattr(_state, "sampling", False):
            try:
                _ensure_fits(models, memory_required)
            except Exception:
                log.exception("memory guard: could not check the load; loading as usual")
        return original(models, memory_required, *args, **kwargs)

    load_models_gpu._spark_guarded = True
    mm.load_models_gpu = load_models_gpu
    return True


def _ensure_fits(models, memory_required):
    import comfy.model_management as mm

    available = mem_available()
    if available is None:
        return
    loading = 0
    for model in models:
        try:
            loading += max(0, int(model.model_size()) - int(model.loaded_size()))
        except Exception:
            continue
    sampling_bytes = memory_required if 0 < memory_required < 1e15 else 0
    need = loading + int(sampling_bytes) + int(mm.extra_reserved_memory()) + _reserve()
    if available >= need:
        return
    log.info("memory guard: loading %s (+%s sampling) here needs %s, %s available",
             _gib(loading), _gib(sampling_bytes), _gib(need), _gib(available))
    # ComfyUI frees its own other models as part of the load; what it cannot
    # free is the ranks' memory, so that is the step this adds.
    recycle_cluster("local load")


def _wrap_executor():
    """At the start of every job: bump the generation and trim the caches."""
    import execution

    cls = execution.PromptExecutor
    original = cls.execute_async
    if getattr(original, "_spark_guarded", False):
        return True

    @functools.wraps(original)
    async def execute_async(self, *args, **kwargs):
        global GENERATION
        GENERATION += 1
        STATS["jobs"] += 1
        if enabled():
            try:
                _trim_caches()
            except Exception:
                log.exception("memory guard: could not trim the caches")
        return await original(self, *args, **kwargs)

    execute_async._spark_guarded = True
    cls.execute_async = execute_async
    return True


def _trim_caches():
    from . import te_cache, vae_cache

    dropped = te_cache.drop_older_than(GENERATION - 1) + vae_cache.drop_older_than(GENERATION - 1)
    if dropped:
        log.info("memory guard: dropped %.1f GiB of cache entries from jobs before the previous one",
                 dropped / GIB)


def install():
    """Install every hook that can be installed now. Idempotent."""
    for name, fn in (("executor", _wrap_executor), ("load_models_gpu", _wrap_load_models_gpu),
                     ("loader", _wrap_loader_preflight)):
        if _installed[name]:
            continue
        try:
            _installed[name] = bool(fn())
        except Exception:
            log.exception("memory guard: could not install the %s hook", name)
    return all(_installed.values())


def status():
    return {"enabled": enabled(), "installed": dict(_installed), "generation": GENERATION,
            "available_gib": round((mem_available() or 0) / GIB, 1), **STATS}
