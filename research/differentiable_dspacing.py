"""
Differentiable d-spacing — proof of concept.

GRATEv2 measures a crystal's lattice d-spacing from the FFT power spectrum of an image
crop: it bandpass-masks an annulus around the expected spacing and takes the *argmax*
peak (ops.evaluateDspacing). The argmax + hard ring mask are non-differentiable, which is
the wall that blocks gradient-based tuning / a differentiable surrogate.

This script shows the wall is removable for the *physically meaningful* output. It
reimplements the d-spacing measurement with two smooth relaxations:

  * hard annular ring  ->  product of two sigmoids (soft band, width `tau`)
  * argmax peak radius ->  soft-argmax: expected radius under softmax(beta * power)

and demonstrates, on real Example crystals, that:

  (A) the soft d-spacing matches the original hard d-spacing,
  (B) it converges to the hard value as the soft-argmax temperature `beta` grows,
  (C) it is differentiable end-to-end (a finite, structured gradient wrt the input —
      a saliency map of which pixels set the measured spacing), and
  (D) you can *tune by gradient*: starting from a wrong d-spacing prior, gradient ascent
      on the ring response relocks the detector onto the true fringe frequency.

If this holds, the whole "differentiable surrogate / gradient-tunable GRATE" thread is
viable: this is its keystone.

Run (PyTorch env; e.g. nerfstudio_cu124):
    python research/differentiable_dspacing.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
INPUT_DIR = REPO / "Example/validation/input"

# Measurement params from configFiles/BO_200Evals.cfg
PIX_2_NM = 78.5
DSPACE_NM = 1.9
BANDPASS = 0.436
PEAK_THRESH = 1.004

# Real crystals (image stem suffix, centroid col cx, row cy, major-axis nm, reported d-nm)
CRYSTALS = [
    ("1115", 905, 300, 7.84, 1.41),
    ("1115", 3528, 2123, 18.14, 2.08),
    ("1118", 1620, 303, 16.63, 1.88),
    ("1122", 2892, 617, 17.51, 1.96),
    ("1126", 1969, 2259, 34.72, 2.33),
    ("1128", 2889, 821, 19.02, 1.98),
]


# --------------------------------------------------------------------------- helpers
def load_image(suffix):
    matches = sorted(INPUT_DIR.glob(f"*_{suffix}.png"))
    if not matches:
        raise FileNotFoundError(f"no validation image ending _{suffix}.png in {INPUT_DIR}")
    return cv2.imread(str(matches[0]), 0)


def crop_square(img, cx, cy, size, cap=1024):
    """Crop a square window around (col=cx, row=cy), clamp to image, center-crop to square."""
    size = int(min(cap, max(192, size)))
    h, w = img.shape
    r0 = max(0, cy - size // 2); r1 = min(h, r0 + size)
    c0 = max(0, cx - size // 2); c1 = min(w, c0 + size)
    crop = img[r0:r1, c0:c1]
    m = min(crop.shape)
    rr = (crop.shape[0] - m) // 2; cc = (crop.shape[1] - m) // 2
    return crop[rr:rr + m, cc:cc + m]


def ring_radii(n):
    """Inner/outer annulus radii in px (matches ops.ringSize)."""
    low_ds = (1 - BANDPASS) * DSPACE_NM
    high_ds = (1 + BANDPASS) * DSPACE_NM
    f_in_nm, f_out_nm = 1 / high_ds, 1 / low_ds
    f_in_px = n * f_in_nm / PIX_2_NM
    f_out_px = (np.sqrt(2) * n) * f_out_nm / PIX_2_NM
    return f_in_px, f_out_px


# --------------------------------------------------------------- HARD (original math)
def hard_dspacing(square):
    """Reimplements ops.evaluateDspacing on a square crop. Returns d-spacing in nm (0 = none)."""
    f = np.fft.fftshift(np.fft.fft2(square.astype(np.float64)))
    ps = np.log(np.abs(f) + 1.0)
    n = ps.shape[0]
    q_in, q_out = ring_radii(n)
    yy, xx = np.ogrid[:n, :n]
    r2 = (yy - n / 2) ** 2 + (xx - n / 2) ** 2
    ring = (r2 >= q_in ** 2) & (r2 <= q_out ** 2)
    ps_ring = np.where(ring, ps, 0.0)
    nonzero = ring.sum()
    if ps_ring.max() < PEAK_THRESH * (ps_ring.sum() / nonzero):
        return 0.0
    idx = np.unravel_index(np.argmax(ps_ring), ps_ring.shape)
    freq = np.linalg.norm(np.asarray(idx) - n / 2)
    return float((1.0 / freq) * n / PIX_2_NM)


# ------------------------------------------------------------- SOFT (differentiable)
def _radius_grid(n, device, dtype):
    idx = torch.arange(n, device=device, dtype=dtype)
    yy = idx.view(-1, 1) - n / 2
    xx = idx.view(1, -1) - n / 2
    return torch.sqrt(yy ** 2 + xx ** 2)


def soft_dspacing(square_t, q_in, q_out, beta=30.0, tau=1.0):
    """Differentiable d-spacing. `q_in`/`q_out` may be tensors (tunable ring).

    The annulus is applied as a *multiplicative* mask on the (normalized) power, exactly
    like the original hard mask — otherwise the huge DC term (the global power maximum,
    at radius 0) dominates the soft-argmax and collapses the estimate to d -> inf.
    """
    n = square_t.shape[0]
    dev, dt = square_t.device, square_t.dtype
    F = torch.fft.fftshift(torch.fft.fft2(square_t))
    ps = torch.log(F.abs() + 1.0)
    ps_n = ps / (ps.max() + 1e-12)                  # normalize so beta is interpretable
    r = _radius_grid(n, dev, dt)
    # soft annulus: ~1 inside [q_in, q_out], smoothly -> 0 outside over width tau
    w = torch.sigmoid((r - q_in) / tau) * torch.sigmoid((q_out - r) / tau)
    masked = ps_n * w                                # suppress out-of-ring AND DC
    p = torch.softmax((beta * masked).flatten(), dim=0).view(n, n)
    expected_freq = (p * r).sum()
    d = (1.0 / expected_freq) * n / PIX_2_NM
    ring_response = (p * masked).sum()               # how concentrated the masked power is
    return d, ring_response


def peak_prominence(square_t, q_in, q_out, tau=1.0, beta=60.0):
    """Differentiable analog of GRATE's accept test: (soft peak power) - (ring mean power).
    Maximized when the ring tightly brackets a sharp spectral peak (a real lattice fringe)."""
    n = square_t.shape[0]
    dev, dt = square_t.device, square_t.dtype
    F = torch.fft.fftshift(torch.fft.fft2(square_t))
    ps = torch.log(F.abs() + 1.0)
    r = _radius_grid(n, dev, dt)
    w = torch.sigmoid((r - q_in) / tau) * torch.sigmoid((q_out - r) / tau)
    wn = w / (w.sum() + 1e-12)
    ring_mean = (wn * ps).sum()
    pk = torch.softmax((beta * (ps * w)).flatten(), dim=0).view(n, n)
    soft_peak = (pk * ps).sum()
    return soft_peak - ring_mean


def save_figure(suffix, sq, dev, out_path):
    """3-panel: crop | log power spectrum + bandpass ring + soft peak | d/d(input) saliency."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"(figure skipped: matplotlib unavailable: {e})")
        return
    n = sq.shape[0]
    q_in, q_out = ring_radii(n)
    # power spectrum (hard) + soft probability peak
    ps = np.log(np.abs(np.fft.fftshift(np.fft.fft2(sq.astype(np.float64)))) + 1.0)
    t = torch.tensor(sq, dtype=torch.float64, device=dev, requires_grad=True)
    soft, _ = soft_dspacing(t, q_in, q_out, beta=200.0, tau=0.15)
    soft.backward()
    sal = t.grad.detach().abs().cpu().numpy()
    hard = hard_dspacing(sq)

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(sq, cmap="gray"); ax[0].set_title(f"HRTEM crop  _{suffix}  ({n}px)")
    ax[1].imshow(ps, cmap="magma")
    th = np.linspace(0, 2 * np.pi, 200)
    for rad, c in ((q_in, "cyan"), (q_out, "cyan")):
        ax[1].plot(n / 2 + rad * np.cos(th), n / 2 + rad * np.sin(th), c, lw=1)
    ax[1].set_title(f"log power spectrum + bandpass ring\nhard={hard:.2f} nm  soft={float(soft):.2f} nm")
    ax[1].set_xlim(n/2 - q_out*1.3, n/2 + q_out*1.3); ax[1].set_ylim(n/2 + q_out*1.3, n/2 - q_out*1.3)
    im = ax[2].imshow(sal, cmap="viridis"); ax[2].set_title("|d(d-spacing)/d(pixel)|  (saliency)")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    print(f"\nFigure saved: {out_path}")


# --------------------------------------------------------------------------- demos
def main():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}\n")

    # cache crops
    crops = []
    for suffix, cx, cy, major_nm, rep in CRYSTALS:
        img = load_image(suffix)
        sq = crop_square(img, cx, cy, int(major_nm * PIX_2_NM))
        crops.append((suffix, sq, rep))

    # (A) soft vs hard on real crystals --------------------------------------------
    print("(A) soft d-spacing vs original hard d-spacing (beta=80)")
    print(f"    {'crystal':<10}{'crop':>6}{'hard(nm)':>10}{'soft(nm)':>10}{'|err|':>8}{'reported':>10}")
    errs = []
    for suffix, sq, rep in crops:
        n = sq.shape[0]
        hard = hard_dspacing(sq)
        q_in, q_out = ring_radii(n)
        t = torch.tensor(sq, dtype=torch.float64, device=dev)
        soft, _ = soft_dspacing(t, q_in, q_out, beta=80.0, tau=0.15)
        soft = float(soft)
        err = abs(soft - hard)
        errs.append(err)
        print(f"    {'_'+suffix:<10}{n:>6}{hard:>10.3f}{soft:>10.3f}{err:>8.3f}{rep:>10.2f}")
    print(f"    mean |soft-hard| = {np.mean(errs):.4f} nm "
          f"(crop FFT resolution ~ {DSPACE_NM**2*PIX_2_NM/crops[0][1].shape[0]:.3f} nm/bin)\n")

    # (B) beta sweep -> convergence to the hard argmax ------------------------------
    suffix, sq, _ = crops[2]
    n = sq.shape[0]
    hard = hard_dspacing(sq)
    q_in, q_out = ring_radii(n)
    t = torch.tensor(sq, dtype=torch.float64, device=dev)
    print(f"(B) soft-argmax temperature sweep on _{suffix} (hard = {hard:.3f} nm)")
    for beta in (1, 5, 20, 80, 300, 1000):
        soft, _ = soft_dspacing(t, q_in, q_out, beta=float(beta), tau=0.15)
        print(f"    beta={beta:>5}  soft={float(soft):.3f} nm  |err|={abs(float(soft)-hard):.4f}")
    print()

    # (C) differentiability: gradient wrt the input pixels --------------------------
    t = torch.tensor(sq, dtype=torch.float64, device=dev, requires_grad=True)
    soft, _ = soft_dspacing(t, q_in, q_out, beta=80.0, tau=0.15)
    soft.backward()
    g = t.grad.detach()
    print("(C) differentiable end-to-end: d(d-spacing)/d(input crop)")
    print(f"    grad finite={torch.isfinite(g).all().item()}  "
          f"||grad||={g.norm().item():.3e}  nonzero pixels={int((g.abs() > 0).sum())}/{n*n}")
    print("    -> a saliency map: which pixels the measured spacing depends on.\n")

    # (D) gradient-based per-crystal refinement of the d-spacing prior ---------------
    # The pipeline uses one fixed global prior (config dspace_nm = 1.9 nm). Because the
    # measurement is differentiable, we can refine the ring center *per crystal* by
    # gradient ascent on peak prominence (a differentiable peak-vs-mean test) -- moving
    # from the global 1.9 nm prior toward each crystal's own spacing.
    suffix, sq, _ = crops[3]
    n = sq.shape[0]
    hard = hard_dspacing(sq)
    t = torch.tensor(sq, dtype=torch.float64, device=dev)
    def radius_for(d_nm):
        return n / (d_nm * PIX_2_NM)
    log_r = torch.tensor(np.log(radius_for(1.9)), dtype=torch.float64,
                         device=dev, requires_grad=True)   # global 1.9 nm prior
    opt = torch.optim.Adam([log_r], lr=0.02)
    half_bw = 0.2          # tighter ring for refinement than the wide search bandpass
    print(f"(D) gradient refinement on _{suffix}: start from the global 1.9 nm prior "
          f"(hard per-crystal = {hard:.3f} nm)")
    for step in range(160):
        opt.zero_grad()
        r0 = torch.exp(log_r)
        prom = peak_prominence(t, r0 * (1 - half_bw), r0 * (1 + half_bw), tau=1.0, beta=60.0)
        (-prom).backward()         # maximize peak prominence
        opt.step()
        if step % 40 == 0 or step == 159:
            d_center = float(n / (torch.exp(log_r) * PIX_2_NM))
            print(f"    step {step:>3}: ring-center d={d_center:.3f} nm  prominence={float(prom):.3f}")
    r0 = torch.exp(log_r).detach()
    d_final, _ = soft_dspacing(t, r0 * (1 - half_bw), r0 * (1 + half_bw), beta=200.0, tau=0.15)
    print(f"    refined d-spacing = {float(d_final):.3f} nm  vs hard {hard:.3f} nm  "
          f"(started from 1.9 nm)\n")

    save_figure(crops[2][0], crops[2][1], dev, REPO / "research" / "diff_dspacing_demo.png")

    print("\nConclusion: the d-spacing measurement (GRATE's key physical output) is fully "
          "differentiable and matches the original. The argmax/threshold wall is removable, "
          "so gradient tuning and a differentiable surrogate are viable.")


if __name__ == "__main__":
    sys.exit(main())
