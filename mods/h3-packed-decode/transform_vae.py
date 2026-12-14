#!/usr/bin/env python3
"""MiniMax H3 ViT3DDecoder: channels per pixel from the loaded projection.

Stock fixes `out_channels = 3` in the constructor and reshapes the head's
output with it, so a checkpoint whose `decoder.proj_out` emits 12 channels per
pixel (RGB x a 2x2 sub-pixel block, MiniMax-H3-X2-Detail) fails in that
reshape. Here the count is a property read off `proj_out.weight`, which is 3
for the stock VAE: its decode is the same code with the same numbers.
`_finalize_pixels` repeats the per-colour mean/std across a colour's
sub-pixels (the head emits R block, G block, B block), and `unpack_output`
turns the blocks into a picture at r x the size (pixel_shuffle, a frame at a
time); it returns a 3-channel input as is.

Reads source on stdin, writes patched source to stdout; echoes the input
unchanged when an anchor is missing, so the caller reports anchor-not-found.
"""
import os
import sys

MARKER = os.environ["MARKER"]
src = sys.stdin.read()
orig = src

edits = [
    ("""        self.patch_size_t = patch_size_t
        self.out_channels = out_channels
        self.num_register_tokens = num_register_tokens
""", """        self.patch_size_t = patch_size_t
        self.num_register_tokens = num_register_tokens
"""),
    ("""        self.proj_out = ops.Linear(dim, out_channels * patch_size_t * patch_size * patch_size)

    def forward(self, x):
""", f"""        self.proj_out = ops.Linear(dim, out_channels * patch_size_t * patch_size * patch_size)

    {MARKER} - channels per pixel from the loaded head (3 stock, 12 for a 2x2 sub-pixel head).
    @property
    def out_channels(self):
        return int(self.proj_out.weight.shape[0]) // (self.patch_size_t * self.patch_size * self.patch_size)

    @out_channels.setter
    def out_channels(self, value):
        if int(value) != self.out_channels:
            raise ValueError(f"this decoder emits {{self.out_channels}} channels per pixel, not {{value}}")

    def forward(self, x):
"""),
    ("""    def _finalize_pixels(self, part):
        # raw decoder output -> float32 pixels in [0, 1] (the VAE wrapper's process_output is identity)
        part = part * self.pixel_std.to(device=part.device, dtype=torch.float32)
        return part.add_(self.pixel_mean.to(device=part.device, dtype=torch.float32)).clamp_(0.0, 1.0)
""", f"""    def _finalize_pixels(self, part):
        # raw decoder output -> float32 pixels in [0, 1] (the VAE wrapper's process_output is identity)
        mean, std = self.pixel_mean, self.pixel_std
        if part.shape[1] != mean.shape[1]:
            {MARKER} - a sub-pixel head emits R block, G block, B block: each colour's statistic repeats.
            mean = mean.repeat_interleave(part.shape[1] // mean.shape[1], dim=1)
            std = std.repeat_interleave(part.shape[1] // std.shape[1], dim=1)
        part = part * std.to(device=part.device, dtype=torch.float32)
        return part.add_(mean.to(device=part.device, dtype=torch.float32)).clamp_(0.0, 1.0)

    def unpack_output(self, pixels):
        \"\"\"[B, 3*r*r, T, H, W] finished sub-pixel blocks -> [B, 3, T, H*r, W*r]; a 3-channel input as is.\"\"\"
        channels = int(pixels.shape[1])
        if channels == 3 or getattr(self, "packed_bytes", False):
            # packed_bytes: the caller unpacks a chunk at a time on the device (X2
            # decode), so the full-size picture never exists on the host.
            return pixels
        r = math.isqrt(channels // 3)
        if 3 * r * r != channels:
            raise ValueError(f"{{channels}} decoder channels are not RGB sub-pixel blocks")
        b, _, t, h, w = pixels.shape
        out = torch.empty((b, 3, t, h * r, w * r), dtype=pixels.dtype, device=pixels.device)
        if out.device.type == "cpu":
            # GB10: a device-to-host copy into pages the CPU has not written runs at
            # about 0.13 GB/s; into pre-touched pages at about 52 GB/s (measured,
            # 1 GiB). A memset first costs ~14 ms per GiB.
            out.zero_()
        # On the compute device a few frames at a time: the decoded batch lives on
        # the host, and a host-side shuffle of a 2x pass is gigabytes of strided copy.
        # Each (batch, channel) plane's frame range is contiguous on both sides, so
        # it crosses as is: a chunk taken across planes would be gathered on the
        # host first.
        device = comfy.model_management.get_torch_device()
        step = 8
        for i in range(0, t, step):
            j = min(i + step, t)
            part = torch.stack([torch.stack([pixels[bi, c, i:j].to(device, non_blocking=True)
                                             for c in range(channels)]) for bi in range(b)])
            part = part.permute(0, 2, 1, 3, 4).reshape(b * (j - i), channels, h, w)
            part = F.pixel_shuffle(part, r).reshape(b, j - i, 3, h * r, w * r).permute(0, 2, 1, 3, 4)
            for bi in range(b):
                for c in range(3):
                    out[bi, c, i:j].copy_(part[bi, c].contiguous())
        return out
"""),
    # An 8-bit output buffer (packed_bytes, X2 decode): each finished part is
    # converted on the device as Continuity converts frames, (x * 255).clamp(0,
    # 255).byte(), before it crosses to the host - a quarter of the float bytes.
    ("""            part = self._finalize_pixels(part)
            copy_frames = min(part_frames, max(0, dec.shape[2] - write_pos))
""", f"""            part = self._finalize_pixels(part)
            if dec.dtype == torch.uint8:  {MARKER} - 8-bit output: converted on the device
                part = (part * 255).clamp_(0, 255).byte()
            copy_frames = min(part_frames, max(0, dec.shape[2] - write_pos))
"""),
    ("""            dec = self._finalize_pixels(dec)
            if output_buffer is None:
                return dec
            output_buffer.copy_(dec)
""", f"""            dec = self._finalize_pixels(dec)
            if output_buffer is None:
                return dec
            if output_buffer.dtype == torch.uint8:  {MARKER} - 8-bit output: converted on the device
                dec = (dec * 255).clamp_(0, 255).byte()
            output_buffer.copy_(dec)
"""),
]
for old, new in edits:
    if src.count(old) != 1:
        sys.stdout.write(orig); sys.exit(0)
    src = src.replace(old, new, 1)
if "\nimport math\n" not in src or "import torch.nn.functional as F\n" not in src:
    sys.stdout.write(orig); sys.exit(0)
sys.stdout.write(src)
