"""Motion Jump Mask: a ComfyUI node that finds sudden motion jumps in a frame
batch and outputs a pixel-space mask over the frames around each jump.

Feed the mask to drozbay's "MVEx Mask To Latent Space" (MaskVidExperiments)
to reduce it to latent space for a second, masked resampling pass.
"""

import gc
import logging

import torch
import torch.nn.functional as F

log = logging.getLogger("MotionJumpMask")

ANALYSIS_WIDTH = 384   # frames are analysed at this width; full size is kept for the mask
BLOCK = 16             # block size for block matching, in analysis pixels
WINDOW = 12            # frames either side used to judge what "smooth" motion is


def _gray_small(images, chunk=16):
    """[T,H,W,C] 0..1 -> [T,h,w] grayscale at ANALYSIS_WIDTH.
    Works a few frames at a time so no full-resolution copy of the whole
    batch is ever made; only the small analysis frames are kept."""
    t, h, w = images.shape[0], images.shape[1], images.shape[2]
    nh = max(BLOCK * 2, round(h * ANALYSIS_WIDTH / w)) if w > ANALYSIS_WIDTH else h
    nw = ANALYSIS_WIDTH if w > ANALYSIS_WIDTH else w
    out = torch.empty((t, nh, nw), dtype=torch.float32)
    for s in range(0, t, chunk):
        x = images[s:s + chunk, ..., :3].float()
        g = (x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114)[:, None]
        del x
        if (nh, nw) != (h, w):
            g = F.interpolate(g, size=(nh, nw), mode="area")
        out[s:s + chunk] = g[:, 0].cpu()
        del g
    return out


def _block_motion(g, radius, chunk=32):
    """Integer block-matching motion vectors between consecutive frames.
    Returns [T-1, 2, hb, wb] (dx, dy) per block, the same idea as the motion
    vectors stored in an MP4, computed from the decoded frames."""
    _, h, w = g.shape
    hb, wb = (h - 2 * radius) // BLOCK, (w - 2 * radius) // BLOCK
    if hb < 1 or wb < 1:
        raise ValueError("frames are too small for the motion search")
    out = []
    for s in range(0, g.shape[0] - 1, chunk):
        a = g[s:s + chunk + 1]
        prev, cur = a[:-1], a[1:]
        ca = prev[:, radius:radius + hb * BLOCK, radius:radius + wb * BLOCK]
        best = torch.full((ca.shape[0], hb, wb), float("inf"), device=g.device)
        vx = torch.zeros_like(best)
        vy = torch.zeros_like(best)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                cb = cur[:, radius + dy:radius + dy + hb * BLOCK, radius + dx:radius + dx + wb * BLOCK]
                cost = F.avg_pool2d((ca - cb).abs()[:, None], BLOCK)[:, 0]
                # tiny bias towards zero motion so flat areas don't pick random vectors
                cost = cost + 1e-4 * (abs(dx) + abs(dy))
                m = cost < best
                best = torch.where(m, cost, best)
                vx = torch.where(m, torch.full_like(vx, dx), vx)
                vy = torch.where(m, torch.full_like(vy, dy), vy)
        out.append(torch.stack([vx, vy], 1))
    return torch.cat(out)


def _neighbours(n, t):
    lo, hi = max(0, t - WINDOW), min(n, t + WINDOW + 1)
    return [k for k in range(lo, hi) if k != t]


def _motion_signal(g, radius):
    """Per transition: how far this step's motion field departs from the
    motion the surrounding frames agree on. Smooth motion (pans, zooms, steady
    movement) matches its neighbours and scores low; a skip, stutter or
    sudden lurch does not."""
    v = _block_motion(g, radius)                  # [N,2,hb,wb], N = T-1
    n = v.shape[0]
    mag = v.norm(dim=1).mean((1, 2))
    dev = torch.zeros(n)
    for t in range(n):
        nb = _neighbours(n, t)
        if not nb:
            continue
        ref = v[nb].median(0).values
        # relative to how fast things are moving locally, so fast smooth
        # motion is not mistaken for a jump; floor keeps static shots stable
        dev[t] = (v[t] - ref).norm(dim=0).mean() / max(float(mag[nb].median()), 0.5)
    return dev


def _robust_scores(sig, rel_floor):
    """Robust z-score of each transition against its local window."""
    n = sig.shape[0]
    z = torch.zeros(n)
    for t in range(n):
        nb = _neighbours(n, t)
        if len(nb) < 3:
            continue
        s = sig[nb]
        med = s.median()
        mad = (s - med).abs().median() * 1.4826
        z[t] = (sig[t] - med) / torch.clamp(mad, min=max(float(med) * rel_floor, 1e-4))
    return z


def detect_jumps(images, threshold=8.0, search_radius=8):
    """Returns (frame indices where a jump lands, z-scores per transition).
    A jump at frame i means the motion from frame i-1 to frame i is sudden."""
    g = _gray_small(images)
    if g.shape[0] < 3:
        return [], torch.zeros(max(0, g.shape[0] - 1))
    sig = _motion_signal(g, search_radius).cpu()
    z = _robust_scores(sig, 0.10)
    # keep peaks only: a jump often disturbs the next transition too
    jumps = []
    for t in range(z.shape[0]):
        if z[t] < threshold:
            continue
        lo, hi = max(0, t - 2), min(z.shape[0], t + 3)
        if lo + int(z[lo:hi].argmax()) == t:
            jumps.append(t + 1)
    return jumps, z


class MotionJumpMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Decoded video frames. Mask size and frame count are taken from these."}),
                "mask_frames": ("INT", {"default": 4, "min": 1, "max": 256,
                                        "tooltip": "How many frames to mask at each jump."}),
                "placement": (["centered", "after", "before"], {"default": "centered",
                              "tooltip": "centered: frames on both sides of the jump. after: the jump frame and the ones following. before: the frames leading into it."}),
                "threshold": ("FLOAT", {"default": 8.0, "min": 1.0, "max": 100.0, "step": 0.5,
                                        "tooltip": "How far a frame's motion must break from the surrounding smooth motion to count as a jump. Lower finds more jumps, higher only the strongest."}),
            },
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "run"
    CATEGORY = "mask/video"
    DESCRIPTION = ("Detects sudden motion jumps between frames (ignoring smooth motion) and outputs a pixel-space "
                   "mask, white on the frames around each jump. Feed it to MVEx Mask To Latent Space.")

    def run(self, images, mask_frames, placement, threshold):
        t, h, w = images.shape[0], images.shape[1], images.shape[2]
        with torch.no_grad():
            jumps, _ = detect_jumps(images, threshold)
        # Per-frame on/off, then broadcast to full size as a view: the mask
        # costs a few bytes per frame instead of frames x height x width floats.
        on = torch.zeros(t, dtype=torch.float32)
        for j in jumps:
            if placement == "after":
                a = j
            elif placement == "before":
                a = j - mask_frames
            else:
                a = j - mask_frames // 2
            on[max(0, a):min(t, a + mask_frames)] = 1.0
        mask = on[:, None, None].expand(t, h, w)
        marked = [i for i in range(t) if on[i] > 0]
        log.info("MotionJumpMask: %d frames, jumps at %s, masked frames %s", t, jumps, marked)
        print(f"[MotionJumpMask] jumps at frames {jumps}; masked {len(marked)} of {t} frames")
        # free the analysis tensors before handing back to ComfyUI
        del images
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return (mask,)


NODE_CLASS_MAPPINGS = {"MotionJumpMask": MotionJumpMask}
NODE_DISPLAY_NAME_MAPPINGS = {"MotionJumpMask": "Motion Jump Mask"}
