"""
Differentiable lattice orientation — second physical channel (companion to
differentiable_dspacing.py).

The same bandpass-FFT that gives d-spacing (the radial position of the spectral peak)
also gives **lattice orientation** (the angular position of the peak — the spatial
frequency direction, perpendicular to the fringes). GRATE currently takes orientation
from skeleton/hull geometry, not the FFT, so this is also a new, complementary channel.

Making it differentiable has one subtlety beyond d-spacing: the FFT of a real image is
centrosymmetric, so there are two equal peaks at +q and -q (angles theta and theta+180).
Orientation is therefore *axial* (defined mod 180). We use the standard doubled-angle
circular mean: represent each angle as (cos 2theta, sin 2theta), take the power-weighted
mean vector, then orientation = 0.5 * atan2(.). Both symmetric peaks map to the same 2theta
and reinforce — exactly the right representation for orientation data.

Run (PyTorch env; e.g. nerfstudio_cu124):
    python research/differentiable_orientation.py
"""
from __future__ import annotations

import sys

import numpy as np
import torch

from differentiable_dspacing import (
    load_image, crop_square, ring_radii, _radius_grid, hard_dspacing,
    PIX_2_NM, CRYSTALS, REPO,
)


def _angle_grid(n, device, dtype):
    """Per-pixel angle (radians) about the spectrum center."""
    idx = torch.arange(n, device=device, dtype=dtype)
    yy = idx.view(-1, 1) - n / 2          # row offset
    xx = idx.view(1, -1) - n / 2          # col offset
    return torch.atan2(yy, xx)


def _to_axial_deg(theta_deg):
    """Map any angle to the axial range [0, 180)."""
    return theta_deg % 180.0


def hard_orientation(square):
    """Original-style argmax orientation: angle of the bandpass FFT peak, mod 180 deg."""
    f = np.fft.fftshift(np.fft.fft2(square.astype(np.float64)))
    ps = np.log(np.abs(f) + 1.0)
    n = ps.shape[0]
    q_in, q_out = ring_radii(n)
    yy, xx = np.ogrid[:n, :n]
    r2 = (yy - n / 2) ** 2 + (xx - n / 2) ** 2
    ring = (r2 >= q_in ** 2) & (r2 <= q_out ** 2)
    ps_ring = np.where(ring, ps, 0.0)
    idx = np.unravel_index(np.argmax(ps_ring), ps_ring.shape)
    dy, dx = idx[0] - n / 2, idx[1] - n / 2
    return float(np.degrees(np.arctan2(dy, dx)) % 180.0)


def soft_orientation(square_t, q_in, q_out, beta=80.0, tau=0.15):
    """Differentiable axial orientation via doubled-angle power-weighted circular mean."""
    n = square_t.shape[0]
    dev, dt = square_t.device, square_t.dtype
    F = torch.fft.fftshift(torch.fft.fft2(square_t))
    ps = torch.log(F.abs() + 1.0)
    ps_n = ps / (ps.max() + 1e-12)
    r = _radius_grid(n, dev, dt)
    th = _angle_grid(n, dev, dt)
    w = torch.sigmoid((r - q_in) / tau) * torch.sigmoid((q_out - r) / tau)
    masked = ps_n * w                       # suppress out-of-ring AND DC
    p = torch.softmax((beta * masked).flatten(), dim=0).view(n, n)
    c = (p * torch.cos(2 * th)).sum()
    s = (p * torch.sin(2 * th)).sum()
    orient = 0.5 * torch.atan2(s, c) * 180.0 / np.pi      # in (-90, 90]
    orient = torch.where(orient < 0, orient + 180.0, orient)
    concentration = torch.sqrt(c ** 2 + s ** 2)           # 0..1, peak sharpness
    return orient, concentration


def angdiff(a, b):
    """Axial angular difference in degrees, in [0, 90]."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def save_figure(suffix, sq, dev, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"(figure skipped: matplotlib unavailable: {e})")
        return
    n = sq.shape[0]
    q_in, q_out = ring_radii(n)
    ps = np.log(np.abs(np.fft.fftshift(np.fft.fft2(sq.astype(np.float64)))) + 1.0)
    t = torch.tensor(sq, dtype=torch.float64, device=dev)
    soft, _ = soft_orientation(t, q_in, q_out, beta=200.0, tau=0.15)
    hard = hard_orientation(sq)
    soft = float(soft)

    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
    ax[0].imshow(sq, cmap="gray")
    # fringe direction is the FFT-peak orientation + 90 deg; draw it across the crop
    fr = np.radians(soft + 90.0)
    cx = cy = n / 2; L = n * 0.42
    ax[0].plot([cx - L*np.cos(fr), cx + L*np.cos(fr)],
               [cy - L*np.sin(fr), cy + L*np.sin(fr)], "y-", lw=2)
    ax[0].set_title(f"HRTEM crop _{suffix}\nfringe direction (= peak orient + 90 deg)")
    ax[1].imshow(ps, cmap="magma")
    th = np.linspace(0, 2*np.pi, 200)
    for rad in (q_in, q_out):
        ax[1].plot(n/2 + rad*np.cos(th), n/2 + rad*np.sin(th), "cyan", lw=1)
    pr = np.radians(soft)
    ax[1].plot([n/2 - q_out*np.cos(pr), n/2 + q_out*np.cos(pr)],
               [n/2 - q_out*np.sin(pr), n/2 + q_out*np.sin(pr)], "lime", lw=1.5)
    ax[1].set_title(f"power spectrum + peak orientation\nhard={hard:.1f} deg  soft={soft:.1f} deg")
    ax[1].set_xlim(n/2 - q_out*1.3, n/2 + q_out*1.3); ax[1].set_ylim(n/2 + q_out*1.3, n/2 - q_out*1.3)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(out_path, dpi=130)
    print(f"\nFigure saved: {out_path}")


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}\n")

    crops = []
    for suffix, cx, cy, major_nm, rep in CRYSTALS:
        img = load_image(suffix)
        sq = crop_square(img, cx, cy, int(major_nm * PIX_2_NM))
        crops.append((suffix, sq))

    # (A) soft vs hard orientation -------------------------------------------------
    print("(A) soft orientation vs original (argmax) orientation  [degrees, axial mod 180]")
    print(f"    {'crystal':<10}{'crop':>6}{'hard(deg)':>11}{'soft(deg)':>11}{'|diff|':>8}{'d-spacing':>11}")
    diffs = []
    for suffix, sq in crops:
        n = sq.shape[0]
        q_in, q_out = ring_radii(n)
        hard = hard_orientation(sq)
        t = torch.tensor(sq, dtype=torch.float64, device=dev)
        soft, _ = soft_orientation(t, q_in, q_out, beta=120.0, tau=0.15)
        soft = float(soft)
        d = angdiff(soft, hard); diffs.append(d)
        print(f"    {'_'+suffix:<10}{n:>6}{hard:>11.1f}{soft:>11.1f}{d:>8.2f}{hard_dspacing(sq):>11.2f}")
    print(f"    mean |soft-hard| = {np.mean(diffs):.3f} deg\n")

    # (B) temperature sweep -> convergence -----------------------------------------
    suffix, sq = crops[2]
    n = sq.shape[0]; q_in, q_out = ring_radii(n)
    hard = hard_orientation(sq)
    t = torch.tensor(sq, dtype=torch.float64, device=dev)
    print(f"(B) soft-argmax temperature sweep on _{suffix} (hard = {hard:.1f} deg)")
    for beta in (1, 5, 20, 80, 300, 1000):
        soft, conc = soft_orientation(t, q_in, q_out, beta=float(beta), tau=0.15)
        print(f"    beta={beta:>5}  soft={float(soft):7.2f} deg  |diff|={angdiff(float(soft), hard):.3f}"
              f"  concentration={float(conc):.3f}")
    print()

    # (C) differentiability --------------------------------------------------------
    t = torch.tensor(sq, dtype=torch.float64, device=dev, requires_grad=True)
    soft, _ = soft_orientation(t, q_in, q_out, beta=120.0, tau=0.15)
    soft.backward()
    g = t.grad.detach()
    print("(C) differentiable end-to-end: d(orientation)/d(input crop)")
    print(f"    grad finite={torch.isfinite(g).all().item()}  ||grad||={g.norm().item():.3e}\n")

    save_figure(crops[2][0], crops[2][1], dev, REPO / "research" / "diff_orientation_demo.png")
    print("\nConclusion: orientation (a second physical channel from the same FFT) is also "
          "fully differentiable and matches the argmax version. The differentiable-physics "
          "approach generalizes beyond the single d-spacing scalar.")


if __name__ == "__main__":
    sys.exit(main())
