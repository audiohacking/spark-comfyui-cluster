# shellcheck shell=bash
# =============================================================================
#  mod: h3-packed-decode
#  The MiniMax H3 video decoder reads its channel count from the weights it
#  loaded instead of assuming 3. A decoder head that emits a 2x2 sub-pixel
#  block per pixel (12 channels, e.g. MiniMax-H3-X2-Detail) then decodes
#  through every path, the cluster's split decode included, and VAE.decode
#  lays the blocks out as a picture at twice the width and height. The stock
#  VAE has a 3-channel head, so its decode is unchanged.
#  Patches: comfy/ldm/minimax/vae.py, comfy/sd.py (the H3 VAE build: out_ch from
#  the checkpoint; VAE.decode, VAE.decode_tiled)
# =============================================================================
MOD_TAG="h3_packed_decode"
MOD_FILES=("comfy/ldm/minimax/vae.py" "comfy/sd.py")

mod_describe() {
  echo "H3 video decoder: channel count from the weights, sub-pixel heads decode at 2x"
}

mod_apply() {
  local a b
  a="$(py_patch_file "comfy/ldm/minimax/vae.py" "$MOD_TAG" "$MOD_DIR/transform_vae.py")" || { echo "vae.py $a"; return 1; }
  b="$(py_patch_file "comfy/sd.py" "$MOD_TAG" "$MOD_DIR/transform_sd.py")" || { echo "sd.py $b"; return 1; }
  echo "vae.py $a, sd.py $b"
}

mod_verify() {
  py_marker_present "comfy/ldm/minimax/vae.py" "$MOD_TAG" && py_marker_present "comfy/sd.py" "$MOD_TAG"
}
