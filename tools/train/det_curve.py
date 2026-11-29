# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["numpy", "scipy", "matplotlib", "soundfile", "torch<2.9"]
# ///
"""DET curves (false rejects against false accepts on normal-deviate axes) for
the paper: the deployed integer model and the teacher, each on VoxCeleb1-O
(whole clips) and on the replay set with both sides replayed through the board.

Uses the voiceprints saved by tools/train/vox_eval.py (data/models/prints), so
no model is run. Writes paper/det.pdf.

Usage: uv run tools/train/det_curve.py
"""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "tools" / "train"))
import vox_eval  # noqa: E402

_PRINTS = _ROOT / "data" / "models" / "prints"
_BLUE, _ORANGE = "#257de0", "#f47230"  # Categorical slots 1 and 2 (validated, light mode).
_INK, _MUTED = "#191919", "#666666"


def det(scores: np.ndarray, same: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores)
    s = same[order]
    fa = np.cumsum(~s) / (~s).sum()
    fr = 1 - np.cumsum(s) / s.sum()
    return fa, fr


def trial_scores(model: str, test: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    p = np.load(_PRINTS / f"{model}__{test}.npy")
    return np.einsum("ij,ij->i", p[a], p[b])


def main() -> int:
    vsame, _, va, vb = vox_eval.read_trials()
    rsame, _, _, ra, rb = vox_eval.replay_trials()
    curves = [
        ("Ours, VoxCeleb1-O", _BLUE, "-", trial_scores("tcs_noise.int", "vox1o", va, vb), vsame),
        ("Ours, replayed", _BLUE, "--", trial_scores("tcs_noise.int", "replay_board", ra, rb), rsame),
        ("Teacher, VoxCeleb1-O", _ORANGE, "-", trial_scores("teacher", "vox1o", va, vb), vsame),
        ("Teacher, replayed", _ORANGE, "--", trial_scores("teacher", "replay_board", ra, rb), rsame),
    ]
    ticks = np.array([0.1, 0.5, 1, 2, 5, 10, 20, 40])
    lo, hi = norm.ppf(0.0007), norm.ppf(0.6)

    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for t in norm.ppf(ticks / 100):
        ax.axvline(t, color="#e6e6e6", lw=0.5, zorder=0)
        ax.axhline(t, color="#e6e6e6", lw=0.5, zorder=0)
    ax.plot([lo, hi], [lo, hi], color="#bdbdbd", lw=0.5, ls=":", zorder=1)  # EER line.
    for label, color, style, scores, same in curves:
        fa, fr = det(scores, same)
        keep = (fa > 1e-5) & (fr > 1e-5)
        x, y = norm.ppf(fa[keep]), norm.ppf(fr[keep])
        ax.plot(x, y, color=color, ls=style, lw=1.5, label=label, zorder=3)
        k = np.argmin(np.abs(fa - fr))
        eer = (fa[k] + fr[k]) / 2
        e = norm.ppf(eer)
        ax.plot([e], [e], marker="o", ms=4, mfc=color, mec="white", mew=0.8, zorder=4)
        ax.annotate(f"{100 * eer:.1f}%", (e, e), xytext=(5, -2), textcoords="offset points", fontsize=6,
                    color=_INK)
        print(f"{label}: EER {100 * eer:.2f}%")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xticks(norm.ppf(ticks / 100), [f"{t:g}" for t in ticks])
    ax.set_yticks(norm.ppf(ticks / 100), [f"{t:g}" for t in ticks])
    ax.set_xlabel("False accepts (%)", color=_INK)
    ax.set_ylabel("False rejects (%)", color=_INK)
    ax.tick_params(colors=_MUTED, length=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=6, loc="upper right", handlelength=2.6, labelcolor=_INK)
    fig.tight_layout(pad=0.3)
    out = _ROOT / "paper" / "det.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
