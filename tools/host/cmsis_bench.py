# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Compares our convolution kernels with Arm CMSIS-NN's on the chip.

Command 4 (modules/app/main.cc) runs CMSIS-NN's int8 depthwise, 1x1 and
elementwise-add kernels on the TCS network's exact layer shapes and weights,
then our own RunConvolutions(), back to back under the same live load.

Usage (board connected, current firmware flashed):
  uv run tools/host/cmsis_bench.py            # 5 runs
"""

import argparse
import pathlib
import sys
import time

_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "tools" / "host"))
import read_perf  # noqa: E402

_ELF = _ROOT / "bazel-bin" / "modules" / "app" / "app"
_HZ = 168e6


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    bench = read_perf._symbol_address(_ELF, "device_ml_bench")
    command = read_perf._symbol_address(_ELF, "device_ml_voice")  # `command` is the first field.
    rows = []
    for run in range(args.runs):
        done = read_perf._read_words(bench, 1)[0]
        read_perf._write_word(command, 4)
        deadline = time.time() + 20
        while True:
            words = read_perf._read_words(bench, 7)
            if words[0] != done:
                break
            if time.time() > deadline:
                raise SystemExit("error: no result; is the benchmark firmware flashed?")
            time.sleep(0.3)
        _, dw, pw, add, status, ours, pw_ram = words
        status = status - (1 << 32) if status >= 1 << 31 else status
        cmsis = dw + pw + add
        cmsis_ram = dw + pw_ram + add
        rows.append((dw, pw, add, cmsis, ours, status, cmsis_ram))
        print(f"run {run + 1}: CMSIS-NN {1000 * cmsis / _HZ:6.1f} ms (depthwise {1000 * dw / _HZ:.1f}, "
              f"pointwise {1000 * pw / _HZ:.1f}, add {1000 * add / _HZ:.1f}; status {status})   "
              f"CMSIS-NN, weights copied to RAM {1000 * cmsis_ram / _HZ:6.1f} ms   ours {1000 * ours / _HZ:6.1f} ms")
    best = min(rows, key=lambda r: r[3] + r[4])
    print(f"\nCMSIS-NN with weights copied to RAM like ours: {1000 * best[6] / _HZ:.1f} ms "
          f"(ours / CMSIS-NN = {best[4] / best[6]:.2f})")
    print(f"fastest run: CMSIS-NN {1000 * best[3] / _HZ:.1f} ms vs ours {1000 * best[4] / _HZ:.1f} ms "
          f"(ours / CMSIS-NN = {best[4] / best[3]:.2f}); 7.94M multiply-adds -> "
          f"{best[3] / 7.94e6:.2f} vs {best[4] / 7.94e6:.2f} cycles per multiply-add")
    return 0


if __name__ == "__main__":
    sys.exit(main())
