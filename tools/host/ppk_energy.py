# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Energy per network run from a Nordic PPK2 recording.

The PPK2 is in ampere-meter mode across the board's JP1 (IDD) jumper, so it
measures the chip's supply current only, as the paper's table does. Its D0
input is wired to PD11, which the firmware drives high for each network run
(kNetworkMarker in modules/app/main.cc).

Record in the nRF Connect Power Profiler app (100 kS/s, digital channels on)
and export CSV with the digital channels. The parser accepts the app's
column layouts: a time column in ms or us, a current column in uA/mA/nA, and
the digital channels either as one "D0-D7" bit string or as separate columns.

Recordings (set the mode with read_perf.py, then close it before recording):
  uv run tools/host/read_perf.py --mode 1   # listen only: the floor
  uv run tools/host/read_perf.py --mode 2   # network back to back
  uv run tools/host/read_perf.py --mode 0   # normal operation, someone talking

Usage:
  uv run tools/host/ppk_energy.py listen.csv            # mean current and power
  uv run tools/host/ppk_energy.py busy.csv --floor listen.csv
  uv run tools/host/ppk_energy.py speech.csv --floor listen.csv

--volts is the supply at JP1 (the paper's handheld measurement: 2.934 V);
measure it with a meter, the PPK2's ampere-meter mode does not report it.
"""

import argparse
import csv
import pathlib
import re
import sys

import numpy as np

_UNITS = {"na": 1e-9, "ua": 1e-6, "µa": 1e-6, "ma": 1e-3, "a": 1.0}
_TIME_UNITS = {"us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0}


def load(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Returns time (s), current (A) and D0 (bool, or None if absent)."""
    if path.suffix == ".npz":  # From tools/host/ppk_record.py.
        z = np.load(path)
        return z["t"], z["current"], (z["d"] & 1).astype(bool)
    with open(path, newline="") as f:
        rows = csv.reader(f)
        header = [h.strip() for h in next(rows)]
        data = [r for r in rows if r]
    low = [h.lower() for h in header]

    def unit_of(name: str, table: dict[str, float], default: float) -> float:
        m = re.search(r"\(([^)]*)\)", name)
        return table.get(m.group(1).strip().lower(), default) if m else default

    t_col = next(i for i, h in enumerate(low) if h.startswith("time"))
    i_col = next(i for i, h in enumerate(low) if h.startswith("current"))
    t = np.array([float(r[t_col]) for r in data]) * unit_of(header[t_col], _TIME_UNITS, 1e-3)
    amps = np.array([float(r[i_col]) for r in data]) * unit_of(header[i_col], _UNITS, 1e-6)
    d0 = None
    if "d0-d7" in low:  # One bit string per sample, D0 first.
        c = low.index("d0-d7")
        d0 = np.array([r[c].strip()[:1] == "1" for r in data])
    elif "d0" in low:
        c = low.index("d0")
        d0 = np.array([r[c].strip() in ("1", "1.0", "true", "True") for r in data])
    return t, amps, d0


def pulses(d0: np.ndarray, min_samples: int = 100) -> list[tuple[int, int]]:
    """[start, end) sample ranges where D0 is high, dropping cut-off ends."""
    edges = np.diff(d0.astype(np.int8))
    starts = list(np.flatnonzero(edges == 1) + 1)
    ends = list(np.flatnonzero(edges == -1) + 1)
    if ends and starts and ends[0] < starts[0]:
        ends = ends[1:]
    # A run takes ~290 ms; single-sample blips on the logic input are not runs.
    return [(s, e) for s, e in zip(starts, ends) if e - s >= min_samples]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=pathlib.Path)
    parser.add_argument("--floor", type=pathlib.Path, help="Listen-only recording (mode 1) for the floor")
    parser.add_argument("--volts", type=float, default=2.934)
    args = parser.parse_args()

    t, amps, d0 = load(args.csv)
    dt = float(np.median(np.diff(t)))
    seconds = t[-1] - t[0]
    mean = float(amps.mean())
    print(f"{args.csv.name}: {len(t)} samples over {seconds:.1f} s ({1 / dt / 1e3:.0f} kS/s)")
    print(f"  mean {1e3 * mean:.2f} mA = {1e3 * mean * args.volts:.1f} mW at {args.volts:.3f} V "
          f"(1st-99th percentile {1e3 * np.percentile(amps, 1):.1f}-{1e3 * np.percentile(amps, 99):.1f} mA)")

    floor = None
    if args.floor:
        _, floor_amps, _ = load(args.floor)
        floor = float(floor_amps.mean())
        print(f"  floor (listen only) {1e3 * floor:.2f} mA = {1e3 * floor * args.volts:.1f} mW; "
              f"above it: {1e3 * (mean - floor) * args.volts:.1f} mW")

    runs = pulses(d0) if d0 is not None else []
    if not runs:
        print("  no D0 pulses (digital channels not exported, or mode 1)")
        return 0
    width = np.array([(e - s) * dt for s, e in runs])
    charge = np.array([amps[s:e].sum() * dt for s, e in runs])  # Coulombs during each run.
    rate = len(runs) / seconds
    print(f"  {len(runs)} network runs, {rate:.2f}/s; run time {1e3 * np.median(width):.1f} ms median "
          f"({1e3 * np.percentile(width, 5):.1f}-{1e3 * np.percentile(width, 95):.1f} ms, 5th-95th)")
    whole = 1e3 * charge * args.volts
    print(f"  energy during a run (whole chip): {np.median(whole):.2f} mJ median "
          f"({np.percentile(whole, 5):.2f}-{np.percentile(whole, 95):.2f})")
    if floor is not None:
        above = 1e3 * (charge - floor * width) * args.volts
        print(f"  energy per run above the floor: {np.median(above):.2f} mJ median "
              f"({np.percentile(above, 5):.2f}-{np.percentile(above, 95):.2f}); "
              f"from the mean: {1e3 * (mean - floor) * args.volts / rate:.2f} mJ per run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
