"""spark-comfyui-cluster: ComfyUI-Continuity on the dgx-monarch cluster.

Baked into the cluster image beside dgx-monarch (/opt/monarch-nodes), so it
loads only where the cluster nodes do. It gives Continuity's MiniMax H3 family
a "monarch" sampling backend; its two nodes exist only inside Continuity's
expanded graph. See continuity_monarch.py for what that means and what it
refuses.

ComfyUI loads the image's custom-node roots after its own custom_nodes, so
Continuity is normally imported already. Whatever is missing at load (Continuity,
or dgx-monarch when it loads after this pack) is installed by the next prompt:
expansion happens at execution, after every on_prompt handler has run.
"""

import logging

from . import continuity_monarch

from . import face_route
from . import monarch_preview
from . import te_cache
from . import vae_cache
from . import output_formats
from . import mux_threads
from . import memory_guard
from . import cluster_errors
from . import seam_audio
from . import x2_decode
from . import audio_window
from . import audio_lock
from . import piece_preview

te_cache.install()  # every workflow's text encodes, Continuity or not
vae_cache.install()  # every workflow's VAE encodes, Continuity or not
output_formats.install()  # Continuity's saved files show up in the queue and assets

# Built only inside Continuity's expanded graph (continuity_monarch.py).
NODE_CLASS_MAPPINGS = {monarch_preview.NODE_ID: monarch_preview.SparkMonarchPreview,
                       face_route.NODE_ID: face_route.SparkMonarchFaceRoute,
                       continuity_monarch.MESH_FIRST_NODE: continuity_monarch.SparkMonarchMeshFirst}
NODE_DISPLAY_NAME_MAPPINGS = {monarch_preview.NODE_ID: "Cluster preview (spark)",
                              face_route.NODE_ID: "Cluster face pass route (spark)",
                              continuity_monarch.MESH_FIRST_NODE: "Cluster first (spark)"}
# New references start at the default size in the editor (web/ref_size.js);
# the X2 decode row in the resolution popup (web/x2_decode.js).
WEB_DIRECTORY = "./web"

try:
    import server
    from aiohttp import web

    @server.PromptServer.instance.routes.get("/spark/continuity-monarch")
    async def _status(request):
        return web.json_response({**continuity_monarch.status(),
                                  "te_cache": te_cache.status(),
                                  "vae_cache": vae_cache.status(),
                                  "memory_guard": memory_guard.status(),
                                  "cluster_heal": cluster_errors.status(),
                                  "seam_audio": seam_audio.status(),
                                  "x2_decode": x2_decode.status(),
                                  "audio_window": audio_window.status(),
                                  "audio_lock": audio_lock.status(),
                                  "piece_preview": piece_preview.status()})

    # Whether X2 decode can be offered: the overlay in place and the file present.
    @server.PromptServer.instance.routes.get("/spark/x2-decode")
    async def _x2_decode_status(request):
        x2_decode.install()  # Continuity may have loaded after this pack
        return web.json_response(x2_decode.status())

    # A blended seam's sound off the pass's latent or decoded (seam_audio.py).
    @server.PromptServer.instance.routes.get("/spark/seam-audio")
    async def _seam_audio_status(request):
        return web.json_response(seam_audio.status())

    @server.PromptServer.instance.routes.post("/spark/seam-audio")
    async def _seam_audio_set(request):
        try:
            body = await request.json()
            seam_audio.set_mode(str((body or {}).get("mode", "")))
        except Exception as exc:  # noqa: BLE001 - a bad request, said so
            return web.json_response({"error": str(exc), **seam_audio.status()}, status=400)
        return web.json_response(seam_audio.status())
except Exception:
    logging.getLogger("spark.continuity_monarch").exception(
        "Continuity cluster backend: no status route")

def _settle():
    """Install whatever is not in place yet. ComfyUI loads the folders under
    /opt/monarch-nodes in directory order, which is not guaranteed, so this
    pack can load before dgx-monarch: its sampler is then not registered and
    its package not importable yet. Each step is idempotent."""
    monarch_preview.quiet_notices()
    vae_cache.install()  # back on top if dgx-monarch's encode split wrapped it since
    mux_threads.install()  # Continuity may have loaded after this pack
    memory_guard.install()  # dgx-monarch may have loaded after this pack
    seam_audio.install()  # Continuity may have loaded after this pack
    x2_decode.install()  # Continuity may have loaded after this pack
    audio_window.install()  # Continuity may have loaded after this pack
    audio_lock.install()  # Continuity may have loaded after this pack
    piece_preview.install()  # ComfyUI core; idempotent
    installed = continuity_monarch.install()
    if installed:
        monarch_preview.wrap_sampler()
    return installed


_settle()

try:
    import server

    def _on_prompt(json_data):
        try:
            _settle()
        except Exception:  # never fail a prompt over the overlay
            logging.getLogger("spark.continuity_monarch").exception(
                "Continuity cluster backend: install failed")
        return x2_decode.on_prompt(json_data)

    server.PromptServer.instance.add_on_prompt_handler(_on_prompt)
except Exception:
    logging.getLogger("spark.continuity_monarch").warning(
        "Continuity cluster backend: no prompt hook to finish installing from")
