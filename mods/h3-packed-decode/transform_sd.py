#!/usr/bin/env python3
"""VAE.decode / VAE.decode_tiled: lay out a sub-pixel decoder's blocks.

After the decode, before the channels move last, a first-stage model that has
`unpack_output` (the patched MiniMax H3 video VAE) gets the decoded batch to
turn 12 sub-pixel channels into a picture at twice the size. It returns a
3-channel batch as is, and no other model has the method, so every other
decode is untouched.

Reads source on stdin, writes patched source to stdout; echoes the input
unchanged when an anchor is missing, so the caller reports anchor-not-found.
"""
import os
import sys

MARKER = os.environ["MARKER"]
src = sys.stdin.read()
orig = src

hook = (f"        {MARKER} - a sub-pixel decoder's blocks -> the picture (identity at 3 channels).\n"
        "        _unpack = getattr(self.first_stage_model, \"unpack_output\", None)\n"
        "        if _unpack is not None:\n"
        "            {var} = _unpack({var})\n")

# The H3 video VAE is built with a 3-channel head unless told otherwise, and a
# loader that copies into the built model (rather than assigning, as a dynamic
# patcher does) refuses a 12-channel checkpoint on the size of decoder.proj_out.
# out_ch from that tensor: 3 for the stock VAE (the same model as before), 12 for
# a 2x2 sub-pixel head. 1024 = patch_size_t * patch_size**2 (4 * 16 * 16).
build_old = "encoder=\"encoder.conv_in.weight\" in sd, decoder=minimax_layers > 0)"
build_new = ("encoder=\"encoder.conv_in.weight\" in sd, decoder=minimax_layers > 0, "
             "out_ch=(int(sd[\"decoder.proj_out.weight\"].shape[0]) // 1024 "
             "if \"decoder.proj_out.weight\" in sd else 3))  " + MARKER)
if src.count(build_old) != 1:
    sys.stdout.write(orig); sys.exit(0)
src = src.replace(build_old, build_new, 1)

old = """        pixel_samples = pixel_samples.to(self.output_device).movedim(1,-1)
        return pixel_samples

    def prepare_decode("""
if src.count(old) != 1:
    sys.stdout.write(orig); sys.exit(0)
src = src.replace(old, hook.format(var="pixel_samples") + old, 1)

# The preallocated output of a chunked decode: a sub-pixel head's buffer is
# 4x the stock one, and the GPU writes into it. On GB10 a device-to-host copy
# into pages the CPU has not written runs at about 0.13 GB/s (pre-touched: ~52
# GB/s), so it is zero-filled from the CPU first. A 3-channel decoder is as before.
alloc = ("                        pixel_samples = torch.empty(self.first_stage_model.decode_output_shape(samples_in.shape), "
         "device=self.output_device, dtype=self.vae_output_dtype())\n")
if src.count(alloc) != 1:
    sys.stdout.write(orig); sys.exit(0)
# A model asked for packed_bytes (X2 decode) decodes into an 8-bit buffer: the
# model converts each finished part on the device (transform_vae).
alloc_new = alloc.replace("dtype=self.vae_output_dtype())",
                          "dtype=(torch.uint8 if getattr(self.first_stage_model, \"packed_bytes\", False) "
                          "else self.vae_output_dtype()))  " + MARKER)
src = src.replace(alloc, alloc_new + (
    f"                    if (pixel_samples.device.type == \"cpu\" and hasattr(self.first_stage_model, \"unpack_output\")\n"
    f"                            and int(getattr(getattr(self.first_stage_model, \"decoder\", None), \"out_channels\", 3)) != 3):  {MARKER}\n"
    "                        pixel_samples.zero_()\n"), 1)

start = src.find("    def decode_tiled(self, samples,")
end = src.find("    def encode(self, pixel_samples):", start)
if start < 0 or end < 0:
    sys.stdout.write(orig); sys.exit(0)
body = src[start:end]
tail = "        return output.movedim(1, -1)\n"
if body.count(tail) != 1:
    sys.stdout.write(orig); sys.exit(0)
body = body.replace(tail, hook.format(var="output") + tail, 1)
src = src[:start] + body + src[end:]
sys.stdout.write(src)
