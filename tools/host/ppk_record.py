# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "ppk2-api"]
# ///
"""Records the Nordic PPK2 in ampere-meter mode, without the Power Profiler app.

Quit the Power Profiler app first: only one program can hold the PPK2's port.
The app must have programmed the PPK2 once (it does that on first connect).

Usage:
  uv run tools/host/ppk_record.py pins                 # 2 s; which D0-D7 are high, mean current
  uv run tools/host/ppk_record.py record listen.npz --seconds 60 --power on
  uv run tools/host/ppk_record.py session DIR --modes 1 2 --seconds 60

The PPK2 opens its VIN-VOUT switch when the host closes the port, so the chip
loses power (and the mode read_perf.py set) between separate commands. `session`
keeps the port open: it powers the chip, waits for it to boot, and for each
mode sets it over SWD (read_perf.py) and records DIR/mode<N>.npz.

--power on closes the PPK2's VIN-VOUT switch so the board's own supply flows
through the meter (JP1 wiring). It never sources power: the mode is ampere
meter, so VOUT can only carry what arrives on VIN. Default is off.

The .npz (t in s, current in A, d0..d7 as one uint8 per sample) is read by
tools/host/ppk_energy.py.
"""

import argparse
import pathlib
import subprocess
import sys
import time

import numpy as np
from ppk2_api.ppk2_api import PPK2_API, PPK2_Command

_RATE = 100_000


def open_ppk(power: str) -> PPK2_API:
    ports = PPK2_API.list_devices()
    if not ports:
        raise SystemExit("error: no PPK2 found (USB DATA/POWER port connected and switched on?)")
    last = None
    for port in ports:
        try:
            ppk = PPK2_API(port if isinstance(port, str) else port[0], timeout=0.05, write_timeout=1, exclusive=True)
            ppk.stop_measuring()  # A previous run may have left it streaming.
            time.sleep(0.3)
            ppk.ser.reset_input_buffer()
            # The library's get_modifiers() keeps only the last serial chunk of the
            # calibration table, losing most of it (R, GS, GI, O... stay at defaults,
            # ~30% off in the top range on this unit). Read the whole table here.
            ppk._write_serial((PPK2_Command.GET_META_DATA,))
            meta, t0 = b"", time.time()
            while b"END" not in meta and time.time() - t0 < 3:
                meta += ppk.ser.read(4096)
            if b"END" not in meta or b"R4:" not in meta:
                raise RuntimeError("no calibration table")
            ppk._parse_metadata(meta.decode())
            break
        except Exception as e:  # The PPK2 exposes two ports; only one answers.
            last = e
    else:
        raise SystemExit(f"error: could not talk to the PPK2 ({last}); is the Power Profiler app still open?")
    ppk.use_ampere_meter()
    ppk.set_source_voltage(3000)  # Required by the library before measuring; not output in ampere mode.
    ppk.toggle_DUT_power("ON" if power == "on" else "OFF")
    return ppk


def capture(ppk: PPK2_API, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    raw = bytearray()
    ppk.ser.reset_input_buffer()
    ppk.remainder = {"sequence": b"", "len": 0}  # Decoder state from an earlier capture.
    ppk.rolling_avg = ppk.rolling_avg4 = ppk.prev_range = None
    ppk.start_measuring()
    end = time.time() + seconds
    while time.time() < end:
        raw += ppk.ser.read(1 << 16)  # Large blocking reads keep up with 100 kS/s; polling does not.
    ppk.stop_measuring()
    samples, bits = ppk.get_samples(bytes(raw))  # Decoded after the fact so the port never backs up.
    n = min(len(samples), len(bits))
    return np.asarray(samples[:n]) * 1e-6, np.asarray(bits[:n], np.uint8)


def report(amps: np.ndarray, bits: np.ndarray) -> None:
    print(f"{len(amps)} samples ({len(amps) / _RATE:.1f} s at 100 kS/s); mean current {1e3 * amps.mean():.3f} mA")
    for ch in range(8):
        high = float(((bits >> ch) & 1).mean())
        print(f"  D{ch}: high {100 * high:5.1f}% of the time")


def session(out_dir: pathlib.Path, modes: list[int], seconds: float, rate: float = 0) -> int:
    root = pathlib.Path(__file__).resolve().parents[2]
    out_dir.mkdir(parents=True, exist_ok=True)
    ppk = open_ppk("on")
    try:
        time.sleep(4)  # Boot, including the self-test.
        for mode in modes:
            done = subprocess.run(["uv", "run", "--quiet", str(root / "tools/host/read_perf.py"), "--mode", str(mode)],
                                  cwd=root, capture_output=True, text=True)
            if f"Mode set to {mode}" not in done.stdout:
                print(done.stdout[-500:], done.stderr[-500:])
                raise SystemExit(f"error: could not set mode {mode}")
            print(f"mode {mode} set; recording {seconds:.0f} s", flush=True)
            time.sleep(2)
            amps, bits = capture(ppk, seconds)
            report(amps, bits)
            path = out_dir / f"mode{mode}.npz"
            np.savez_compressed(path, t=np.arange(len(amps)) / _RATE, current=amps, d=bits)
            print(f"saved {path}", flush=True)
            if rate:  # The firmware's own run counter, read over SWD before and after `rate` seconds.
                done = subprocess.run(["uv", "run", "--quiet", str(root / "tools/host/read_perf.py"), "--rate", str(rate)],
                                      cwd=root, capture_output=True, text=True)
                print("  " + done.stdout.strip().splitlines()[-1], flush=True)
    finally:
        ppk.ser.close()  # Cuts the chip's power.
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pins")
    p.add_argument("--power", choices=("on", "off"), default="off")
    r = sub.add_parser("record")
    r.add_argument("out", type=pathlib.Path)
    r.add_argument("--seconds", type=float, default=60)
    r.add_argument("--power", choices=("on", "off"), default="off")
    q = sub.add_parser("session")
    q.add_argument("dir", type=pathlib.Path)
    q.add_argument("--modes", type=int, nargs="+", default=[1, 2])
    q.add_argument("--seconds", type=float, default=60)
    q.add_argument("--rate", type=float, default=0, help="Afterwards, count network runs over SWD for this long")
    args = parser.parse_args()

    if args.cmd == "session":
        return session(args.dir, args.modes, args.seconds, args.rate)

    ppk = open_ppk(args.power)
    try:
        amps, bits = capture(ppk, 2 if args.cmd == "pins" else args.seconds)
    finally:
        ppk.ser.close()  # The PPK2 opens the VIN-VOUT switch when the port closes.
    report(amps, bits)
    if args.cmd == "record":
        np.savez_compressed(args.out, t=np.arange(len(amps)) / _RATE, current=amps, d=bits)
        print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
