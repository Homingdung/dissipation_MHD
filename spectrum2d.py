"""Plot 2D MHD energy spectra from `spectrum_all.csv`.

Usage:
    python3 spectrum2d.py                          # latest time
    python3 spectrum2d.py --t 5.0                  # closest time to 5.0
    python3 spectrum2d.py --times 0,5,10,20        # multi-time overlay
    python3 spectrum2d.py --csv path/to/spec.csv   # explicit file
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def pick_nearest_time(t_vals, target):
    return t_vals[np.argmin(np.abs(t_vals - float(target)))]


def read_baseN(param_path):
    if not os.path.exists(param_path):
        return None
    with open(param_path) as f:
        for line in f:
            if line.startswith("baseN:"):
                return int(line.split(":", 1)[1].strip())
    return None


def nyquist_k(df, baseN):
    if baseN is not None:
        return baseN / 2
    # fallback: max K in 2D grid is (N/2)*sqrt(2), so Nyquist ~ max_k / sqrt(2)
    return float(df["k"].max()) / np.sqrt(2)


def plot_single(df, t, out_path, k_ny, title_suffix=""):
    df_t = df[df["t"] == t]
    k     = df_t["k"].values
    E_u   = df_t["E_u"].values
    E_B   = df_t["E_B"].values
    E_tot = df_t["E_total"].values

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(k, E_tot, "-", label="Total")
    ax.loglog(k, E_u,   "-", label="Kinetic")
    ax.loglog(k, E_B,   "-", label="Magnetic")

    # reference slopes, anchored at the middle of the inertial range
    mid = max(1, len(k) // 2)
    k0  = k[mid]
    C53 = E_tot[mid] * (k0 ** (5 / 3))
    C23 = E_tot[mid] * (k0 ** (2 / 3)) * 0.01
    ax.loglog(k, C53 * k ** (-5 / 3), ":",  lw=2, label=r"$k^{-5/3}$")
    ax.loglog(k, C23 * k ** (-2 / 3), "--", lw=2, label=r"$k^{-2/3}$")

    ax.axvline(k_ny, color="grey", ls="-.", lw=1.2,
               label=fr"$k_{{\rm Nyq}}={k_ny:g}$")

    ax.set_xlabel(r"$k$")
    ax.set_ylabel(r"$E(k)$")
    ax.set_title(f"Spectrum at t = {t:.3f}{title_suffix}")
    ax.grid(True, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    print(f"saved {out_path}")
    plt.show()


def plot_overlay(df, times, out_path, channel, k_ny, title_suffix=""):
    fig, ax = plt.subplots(figsize=(6, 4))
    for t in times:
        df_t = df[df["t"] == t]
        k = df_t["k"].values
        y = df_t[channel].values
        ax.loglog(k, y, "-", label=f"t = {t:.2f}")

    # one shared slope reference from the first selected time
    df0 = df[df["t"] == times[0]]
    k = df0["k"].values
    y = df0[channel].values
    mid = max(1, len(k) // 2)
    k0  = k[mid]
    C53 = y[mid] * (k0 ** (5 / 3))
    ax.loglog(k, C53 * k ** (-5 / 3), ":", lw=2, color="k", label=r"$k^{-5/3}$")

    ax.axvline(k_ny, color="grey", ls="-.", lw=1.2,
               label=fr"$k_{{\rm Nyq}}={k_ny:g}$")

    ax.set_xlabel(r"$k$")
    ax.set_ylabel({"E_total": r"$E_{\rm tot}(k)$",
                   "E_u":     r"$E_u(k)$",
                   "E_B":     r"$E_B(k)$",
                   "E_A":     r"$E_A(k)$"}.get(channel, channel))
    ax.set_title(f"{channel} evolution{title_suffix}")
    ax.grid(True, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    print(f"saved {out_path}")
    plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv",     default=None,  help="override path to spectrum_all.csv")
    ap.add_argument("--out_dir", default=None,  help="override output directory for figures")
    ap.add_argument("--t",       type=float, default=None,
                    help="single target time (uses nearest available)")
    ap.add_argument("--times",   default=None,
                    help="comma-separated times for overlay, e.g. 0,5,10,20")
    ap.add_argument("--channel", default="E_total",
                    choices=["E_total", "E_u", "E_B", "E_A"],
                    help="quantity to overlay across times")
    args = ap.parse_args()

    base_dir = "output"
    csv_path = args.csv or os.path.join(base_dir, "spectrum_all.csv")
    out_dir  = args.out_dir or base_dir
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(csv_path):
        raise SystemExit(f"spectrum csv not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if "E_total" not in df.columns:
        df["E_total"] = df["E_u"] + df["E_B"]

    t_vals = np.sort(df["t"].unique())
    print(f"loaded {csv_path}  ({len(t_vals)} time stamps, "
          f"t in [{t_vals.min():.3f}, {t_vals.max():.3f}])")

    baseN = read_baseN(os.path.join(base_dir, "param.txt"))
    k_ny = nyquist_k(df, baseN)
    print(f"baseN = {baseN}, k_Nyquist = {k_ny:g}")

    if args.times:
        targets = [float(s) for s in args.times.split(",")]
        picked = [float(pick_nearest_time(t_vals, tt)) for tt in targets]
        out_path = os.path.join(
            out_dir,
            f"spectrum_{args.channel}_overlay.png"
        )
        plot_overlay(df, picked, out_path, args.channel, k_ny)
    else:
        t = float(pick_nearest_time(t_vals,
                  args.t if args.t is not None else t_vals.max()))
        out_path = os.path.join(out_dir, f"spectrum_t={t:.3f}.png")
        plot_single(df, t, out_path, k_ny)


if __name__ == "__main__":
    main()
