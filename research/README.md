# Research spike — a differentiable d-spacing measurement

**Question:** GRATEv2 is a hand-engineered classical-CV pipeline. The interesting,
uncommon direction isn't "tune it a bit better" — it's whether we can make the
*physically meaningful* measurement **differentiable**, which would unlock gradient-based
tuning, sensitivity/uncertainty analysis, and a fast differentiable *surrogate* of GRATE
trained on its own (label-free) outputs. This spike de-risks the keystone of that idea.

**Target:** the d-spacing measurement (`ops.evaluateDspacing`) — GRATE's key physical
output. It's blocked by two non-differentiable steps: a **hard annular bandpass mask** and
an **argmax** over the FFT power spectrum.

**Approach** (`differentiable_dspacing.py`, PyTorch): replace
- hard ring → product of two sigmoids (soft band), and
- argmax peak radius → **soft-argmax** (expected radius under `softmax(beta · power)`),
applying the ring as a *multiplicative* mask on normalized power (so the huge DC term
doesn't hijack the soft-argmax).

## Results (on real `Example/` crystals, RTX 4070)

| Claim | Result |
|-------|--------|
| **(A) soft ≈ hard** | mean \|soft − hard\| = **0.087 nm** across 6 crystals (FFT bin ≈ 0.46 nm) |
| **(B) soft → hard** as temperature grows | β=1 → 0.03, β=80 → 1.94, β=300 → 2.172, **β=1000 → 2.174 nm = hard exactly** |
| **(C) differentiable end-to-end** | finite gradient `∂(d-spacing)/∂(pixel)` over the whole crop |
| **(D) gradient tuning** | per-crystal refinement from the global 1.9 nm prior → **2.061 nm** (hard = 2.063) |

![demo](diff_dspacing_demo.png)

The saliency panel (right) is the punchline: `∂(d-spacing)/∂(pixel)` lights up the **lattice
fringes themselves** — the differentiable estimate attributes the measurement to the real
periodic structure, not a numerical artifact.

### Second channel: differentiable orientation (`differentiable_orientation.py`)

The same FFT peak's *angle* gives the lattice orientation (a channel GRATE currently takes
from geometry, not the FFT). Orientation is axial (mod 180°), handled with a doubled-angle
power-weighted circular mean so the two centrosymmetric peaks reinforce one estimate.

| Claim | Result |
|-------|--------|
| **soft ≈ hard** | mean \|soft − hard\| = **1.75°** across 6 crystals (most < 0.3°; the 7.9° case is the small weak-peak crop) |
| **soft → hard** | β=20 → 0.14°, **β=1000 → exact**; concentration 0 → 1 |
| **differentiable** | finite `∂(orientation)/∂(pixel)` |

![orientation demo](diff_orientation_demo.png)

The figure confirms the physics: the FFT peaks (green) are perpendicular to the recovered
fringe direction (yellow). **Two independent physical channels — d-spacing and orientation —
are both differentiable from the same transform**, which is what a useful surrogate needs.

## Why this matters / what it unlocks

The argmax+threshold "wall" that makes GRATE non-differentiable is **removable** for the
output that matters, with no loss of fidelity. That makes the following viable:

1. **Gradient-based parameter tuning** of the spectral parameters (vs. the gradient-free
   CMA-ES / Bayesian search) — and end-to-end optimization of the relaxable front-half.
2. **Uncertainty + sensitivity**: the gradient *is* a calibrated sensitivity map; the FFT
   peak sharpness gives a natural confidence on each d-spacing.
3. **A differentiable, real-time surrogate**: distil GRATE (run at scale via the
   multi-GPU track, **no human labels**) into a small differentiable model that emits
   d-spacing / orientation / crystallinity maps in one forward pass — fast enough for
   microscope-in-the-loop, and trainable by gradient.

## Run it

```bash
conda activate nerfstudio_cu124       # any PyTorch env; CUDA optional
python research/differentiable_dspacing.py
```

## Honest caveats / next steps

- This differentiates the **d-spacing** stage only. The skeletonize + graph-clustering
  stages (which decide *where* crystals are) remain non-differentiable — the surrogate
  plan sidesteps them by distillation rather than relaxing them.
- The soft-argmax is an *expected value*; it equals the hard argmax only as β→∞ (shown).
  For tuning, a moderate β gives a smoother landscape at the cost of a small bias.
- Done: differentiable orientation channel (above).
- Next: (i) prototype the distilled surrogate — a small differentiable net trained on
  GRATE's d-spacing + orientation outputs (generated label-free at scale via the multi-GPU
  track) to emit both maps in one forward pass; (ii) benchmark it vs. GRATE and vs. a
  segmentation foundation model on a held-out set; (iii) port to JAX for `jit/grad/vmap`
  on the same HPC GPUs.
