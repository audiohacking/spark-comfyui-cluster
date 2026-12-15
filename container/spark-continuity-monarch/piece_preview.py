"""A Continuity job's result is its full piece, not its first card.

ComfyUI picks a job's preview (`/api/jobs` `preview_output`, what the queue and
job list show as the job's result) as the first saved visual output in node
order (`comfy_execution.jobs.get_outputs_summary`). A multi-card Continuity
piece saves each card's take first (`mmc_takes`, under `takes/`) and the
assembled piece last (`mmc_video`), so the job showed card 1 — a 10-second
clip of a 28-second piece. In the UI the Creator node shows the piece itself,
so this only surfaced on jobs queued through the API.

With this in place, a job that saved a Continuity piece previews that piece
and counts as one output. The count matters for downloads: the asset panel
groups the files registered to a job, and a group of more than one is
downloaded through a ZIP export, never as the file. So the per-card takes are
registered as assets without the job's id (`execution.register_executed_outputs`
and, for a cached replay, `asset_enrichment.register_cached_outputs`): the
files stay in `takes/`, the node still reports them to its UI, the asset
scanner lists them on their own, and the job's group is the piece alone, which
downloads as the mp4. Every other job is unchanged. Nothing in ComfyUI's or
Continuity's files is edited: module functions are wrapped once.
"""
from __future__ import annotations

import functools
import logging

log = logging.getLogger("spark.piece_preview")

PIECE_KEY = "mmc_video"
TAKES_KEY = "mmc_takes"
_MARK = "_spark_piece_preview"
_state = {"installed": False, "reason": "not attempted", "previews": 0, "takes_unlinked": 0}


def status() -> dict:
    return dict(_state)


def piece_of(outputs):
    """The last saved Continuity piece among a job's outputs, enriched the way
    ComfyUI enriches a preview, or None."""
    found = None
    for node_id, node_outputs in (outputs or {}).items():
        if not isinstance(node_outputs, dict):
            continue
        for item in node_outputs.get(PIECE_KEY) or []:
            if isinstance(item, dict) and item.get("type") == "output" and item.get("filename"):
                found = {**item, "nodeId": node_id, "mediaType": item.get("mediaType", PIECE_KEY)}
    return found


def _split_takes(output_ui):
    """(output_ui without the takes, the takes entries) for one node's UI."""
    if not isinstance(output_ui, dict) or not output_ui.get(TAKES_KEY):
        return output_ui, None
    rest = {k: v for k, v in output_ui.items() if k != TAKES_KEY}
    return rest, output_ui[TAKES_KEY]


def _wrap_registration(module, name, takes_job_id_free):
    current = getattr(module, name, None)
    if current is None or getattr(current, _MARK, False):
        return current is not None

    @functools.wraps(current)
    def register(output_ui, job_id, *args, **kwargs):
        return takes_job_id_free(current, output_ui, job_id, *args, **kwargs)

    setattr(register, _MARK, True)
    setattr(module, name, register)
    return True


def _executed(current, output_ui, job_id, asset_manager, *args, **kwargs):
    rest, takes = _split_takes(output_ui)
    if takes is None:
        return current(output_ui, job_id, asset_manager, *args, **kwargs)
    enriched = current(rest, job_id, asset_manager, *args, **kwargs)
    linked_free = current({TAKES_KEY: takes}, None, asset_manager, *args, **kwargs)
    _state["takes_unlinked"] += len(takes)
    return {**enriched, TAKES_KEY: linked_free.get(TAKES_KEY, takes)}


def _cached(current, ui_wrapper, job_id, asset_manager, *args, **kwargs):
    output_ui = (ui_wrapper or {}).get("output")
    rest, takes = _split_takes(output_ui)
    if takes is None:
        return current(ui_wrapper, job_id, asset_manager, *args, **kwargs)
    enriched = current({**ui_wrapper, "output": rest}, job_id, asset_manager, *args, **kwargs)
    linked_free = current({**ui_wrapper, "output": {TAKES_KEY: takes}}, None,
                          asset_manager, *args, **kwargs)
    if enriched is None:
        return enriched
    out = dict(enriched.get("output") or {})
    out[TAKES_KEY] = ((linked_free or {}).get("output") or {}).get(TAKES_KEY, takes)
    return {**enriched, "output": out}


def install() -> bool:
    if _state["installed"]:
        return True
    try:
        from comfy_execution import jobs, asset_enrichment
        import execution
    except Exception as exc:  # noqa: BLE001
        _state["reason"] = f"ComfyUI modules unavailable: {exc}"
        return False
    current = getattr(jobs, "get_outputs_summary", None)
    counted = getattr(jobs, "count_previewable_outputs", None)
    if current is None or counted is None:
        _state["reason"] = "ComfyUI changed: no jobs.get_outputs_summary / count_previewable_outputs"
        log.warning("piece preview not installed: %s", _state["reason"])
        return False
    if not getattr(current, _MARK, False):
        @functools.wraps(current)
        def get_outputs_summary(outputs):
            count, preview = current(outputs)
            piece = piece_of(outputs)
            if piece is not None:
                _state["previews"] += 1
                return 1, piece
            return count, preview

        setattr(get_outputs_summary, _MARK, True)
        jobs.get_outputs_summary = get_outputs_summary
    if not getattr(counted, _MARK, False):
        @functools.wraps(counted)
        def count_previewable_outputs(outputs):
            return 1 if piece_of(outputs) is not None else counted(outputs)

        setattr(count_previewable_outputs, _MARK, True)
        jobs.count_previewable_outputs = count_previewable_outputs
    # execution.py imported register_executed_outputs by name; the cached
    # replay looks register_cached_outputs up in its own module.
    if not (_wrap_registration(execution, "register_executed_outputs", _executed)
            and _wrap_registration(asset_enrichment, "register_cached_outputs", _cached)):
        log.warning("piece preview: ComfyUI changed, takes stay registered to their job")
    _state.update(installed=True, reason="")
    log.info("piece preview installed: a Continuity job previews its full piece")
    return True
