# Motion Jump Mask for ComfyUI

One node that finds sudden motion jumps in a video (stutters, skipped frames, judder), ignores smooth motion, and outputs a mask over the frames around each jump so you can resample just those frames in a second pass.

**Latent + VAE in (or images), mask out.** Mask size and frame count come from the decoded frames.

- **latent + vae (recommended):** the node decodes the video itself, keeps only small 384-wide grayscale copies for analysis, and frees the full-size decode before it returns. Nothing full-size stays in ComfyUI's cache.
- **images:** use already-decoded frames instead. This is used only when no latent is connected.

## Install

Clone into `ComfyUI/custom_nodes/` and restart ComfyUI:

```
cd ComfyUI/custom_nodes
git clone https://github.com/roycho87/comfyui-motion-jump-mask
```

No extra dependencies, only torch, which ComfyUI already has.

## Node: Motion Jump Mask (`mask/video`)

| Widget | Default | What it does |
|---|---|---|
| `mask_frames` | 4 | How many frames to mask at each jump. |
| `placement` | centered | `centered`: frames on both sides of the jump. `after`: the jump frame and the frames after it. `before`: the frames leading into it. |
| `threshold` | 12.0 | How far a frame's motion has to break from the smooth motion around it to count as a jump. Lower finds more jumps. |
| `keep_frames` | off | Turn on to get the decoded frames on the `images` output. Leave off to save memory. |

The console prints the frames it flagged, for example `[MotionJumpMask] jumps at frames [24, 48, 72, 96, 120]; masked 20 of 141 frames`.

## How it detects jumps

1. Each frame is shrunk to 384 px wide and turned to grayscale.
2. Block-matching motion vectors are computed between each pair of frames (16 px blocks, ±8 px search). This is the same idea as the motion vectors stored in an MP4, computed from the decoded frames.
3. Each frame's motion field is compared with the median motion of the 12 frames on either side. Only the blocks that are moving count, so a person walking across a still background isn't drowned out by the static blocks. The difference is scaled by how fast those blocks move.
4. A robust z-score against that window marks spikes. Pans, zooms and steady movement match their neighbours and score low. Skips, stutters and lurches spike. Only the peak of each spike counts, so a jump that disturbs the next frame too is flagged once. The first and last 3 frame steps are never flagged, because there isn't enough motion on one side to compare against.

## Outputs

- **mask**: see below.
- **images**: the decoded frames, for anyone who wants to keep them (for example to save the first pass as an MP4). Turn on `keep_frames` to get them. With it off (the default), this output is a 1-pixel placeholder so no full-size video stays in memory.

### mask

A `MASK` shaped `[frames, height, width]`, set to 1.0 on the masked frames (the whole frame) and 0.0 everywhere else. It is a **pixel-space** mask.

## Resample workflow (MiniMax H3 / LTX-style AV latents)

```
1st pass sampler -> Separate AV Latent -> Motion Jump Mask (latent + vae)
                                                       |
                                         MVEx Mask To Latent Space (vae, auto, temporal_method max)
                                                       |
                video_latent  -> Set Latent Noise Mask (mask)
                audio_latent  -> Set Latent Noise Mask (Solid Mask 0 = audio locked)
                -> Concat AV Latent -> 2nd pass sampler (new seed, same prompt and guider)
```

Use [drozbay's MaskVidExperiments](https://github.com/drozbay/MaskVidExperiments) **MVEx Mask To Latent Space** between this node and Set Latent Noise Mask. ComfyUI's core node interpolates the mask across time, which doesn't match the VAE's frame groups (H3: 1,4,4,4,4). That leaves fractional values at the edges, and with small `mask_frames` it can miss the latent right after the jump. MVEx reduces the mask by the VAE's actual frame groups, so every latent that touches a jump is a clean 1.

If you don't want the resampled frames to come out looking different from their neighbours, use a partial denoise on the second pass instead of the full schedule.

## Tested

On a 141-frame, 1568x672, 24 fps H3 drone shot over a pine forest, it found jumps at frames 24, 48, 72, 96 and 120. Jump scores ran from 15.8 to 39.2, and the highest non-jump score was 5.8. In synthetic tests of a figure walking over a still background (8% to 30% of the frame width), hitches of 3 to 10 px were found with no false flags. Detection took about 4 s on CPU.

## License

GPL-3.0. See [LICENSE](LICENSE).
