# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["numpy", "sounddevice", "soundfile"]
# ///
"""Measures the time from speech onset to the board's first decision.

For each trial: a few seconds of silence, then a LibriSpeech test-clean utterance
(clean read speech that starts from near silence, so its onset is unambiguous)
played through the Mac's speaker. Two things are timestamped on the Mac's clock:
  onset     where speech starts in the clean file (first 10 ms frame within
            30 dB of its 95th-percentile level), placed on the Mac's clock by
            lining up the board's own USB microphone recording with the file
  decision  the first time the firmware's speech-decision counter
            (device_ml_voice.speech_steps, polled over SWD about every 10 ms)
            rises after the onset; it rises when a gated window has been
            scored by the network, i.e. when the board has an answer.
Latency = decision - onset. Resolution is about the polling interval plus the
USB audio timestamping (tens of ms).

Needs the board on both USB ports (ST-LINK for SWD, CN5 for the microphone),
normal mode (0), and a quiet room.

Usage:
  uv run tools/host/latency.py --trials 20
"""

import argparse
import json
import pathlib
import re
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import sounddevice as sd
import soundfile as sf

_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "tools" / "host"))
import read_perf  # noqa: E402

_ELF = _ROOT / "bazel-bin" / "modules" / "app" / "app"
_RATE = 16000
_TCL_PORT = 6668
_FRAME = 160  # 10 ms.


class Swd:
    """One OpenOCD session over its Tcl port, for fast repeated reads."""

    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            ["openocd", "-f", str(read_perf._OPENOCD_CFG), "-c", f"tcl_port {_TCL_PORT}",
             "-c", "telnet_port disabled", "-c", "gdb_port disabled", "-c", "init"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            try:
                self.sock = socket.create_connection(("127.0.0.1", _TCL_PORT), timeout=5)
                return
            except OSError:
                time.sleep(0.2)
        raise SystemExit("error: OpenOCD did not start; is the board's ST-LINK connected?")

    def cmd(self, text: str) -> str:
        self.sock.sendall(text.encode() + b"\x1a")
        out = b""
        while not out.endswith(b"\x1a"):
            out += self.sock.recv(65536)
        return out[:-1].decode(errors="replace")

    def words(self, address: int, count: int) -> list[int]:
        text = self.cmd(f"capture {{mdw 0x{address:08x} {count}}}")
        found = []
        for line in text.splitlines():
            m = re.match(r"^0x[0-9a-f]{8}:((?: [0-9a-f]{8})+)\s*$", line.strip())
            if m:
                found += [int(w, 16) for w in m.group(1).split()]
        return found

    def close(self) -> None:
        try:
            self.cmd(read_perf._RELEASE_SLEEP)
            self.cmd("shutdown")
        finally:
            self.proc.wait(timeout=10)


def find_device(name: str, kind: str) -> int:
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    for i, d in enumerate(sd.query_devices()):
        if name.lower() in d["name"].lower() and d[key] > 0:
            return i
    raise SystemExit(f"error: no {kind} device matching {name!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--silence", type=float, default=4.0, help="Seconds of silence before each clip")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--input", default="device_ml")
    parser.add_argument("--output", default="Mac mini Speakers")
    parser.add_argument("--log", type=pathlib.Path, default=_ROOT / "data" / "latency" / "latency.json")
    args = parser.parse_args()

    files = sorted((_ROOT / "data" / "librispeech" / "LibriSpeech" / "test-clean").glob("*/*/*.flac"))
    files = [f for f in files if 4.0 <= sf.info(str(f)).duration <= 10.0]
    rng = np.random.default_rng(args.seed)
    picks = [files[i] for i in rng.choice(len(files), size=args.trials, replace=False)]

    voice = read_perf._symbol_address(_ELF, read_perf._VOICE_SYMBOL)
    i_mode, i_steps, i_speech = (read_perf._VOICE_FIELDS.index(k) for k in ("mode", "steps", "speech_steps"))

    # Audio from the board, each block stamped with the Mac's monotonic clock.
    blocks: list[tuple[float, np.ndarray]] = []

    def on_audio(indata, frames, when, status):
        adc = time.monotonic() - (when.currentTime - when.inputBufferAdcTime)
        blocks.append((adc, indata[:, 0].copy()))

    polls: list[tuple[float, int, int]] = []
    stop = threading.Event()

    swd = Swd()
    mode = swd.words(voice, i_mode + 1)[i_mode]
    if mode != 0:
        swd.close()
        raise SystemExit(f"error: board is in mode {mode}; set mode 0 (read_perf.py --mode 0)")

    def poll():
        while not stop.is_set():
            w = swd.words(voice, i_speech + 1)
            if len(w) > i_speech:
                polls.append((time.monotonic(), w[i_steps], w[i_speech]))
            time.sleep(0.008)

    output = find_device(args.output, "output")
    results = []
    stream = sd.InputStream(device=find_device(args.input, "input"), channels=1, samplerate=_RATE,
                            dtype="int16", blocksize=_FRAME, callback=on_audio)
    poller = threading.Thread(target=poll, daemon=True)
    try:
        with stream:
            poller.start()
            for n, path in enumerate(picks):
                pcm, rate = sf.read(str(path), dtype="float32")
                time.sleep(args.silence)
                t_play = time.monotonic()
                sd.play(pcm, rate, device=output)
                sd.wait()
                time.sleep(1.5)

                # Onset = where speech starts in the clean clip (first 10 ms frame within 20 dB of its
                # 95th-percentile level), placed on the Mac's clock by lining the board's recording up
                # with the clip (cross-correlation), so a soft start is not missed.
                audio = [(t, b) for t, b in blocks if t_play - 1.0 <= t <= t_play + 4.0]
                if len(audio) < 100:
                    print(f"{n + 1:3d} {path.name}: no audio from the board", flush=True)
                    continue
                t0 = audio[0][0]
                board = np.concatenate([b for _, b in audio]).astype(np.float64)
                clean = pcm if pcm.ndim == 1 else pcm[:, 0]
                if rate != _RATE:
                    clean = np.interp(np.arange(0, len(clean), rate / _RATE), np.arange(len(clean)), clean)
                ref = clean[: 3 * _RATE]
                size = 1 << int(np.ceil(np.log2(len(board) + len(ref))))
                corr = np.fft.irfft(np.fft.rfft(board, size) * np.conj(np.fft.rfft(ref, size)), size)
                lag = int(np.argmax(np.abs(corr[: len(board) - len(ref) + 1])))  # Board sample where the clip starts.
                frames = len(ref) // _FRAME
                level = np.sqrt(np.mean(ref[: frames * _FRAME].reshape(frames, _FRAME) ** 2, axis=1))
                first = int(np.flatnonzero(level >= 0.0316 * np.percentile(level, 95))[0])
                onset = t0 + (lag + first * _FRAME) / _RATE
                floor = None
                before = [s for t, _, s in polls if t <= onset]
                base = before[-1] if before else None
                after = [(t, s) for t, _, s in polls if t > onset and base is not None and s > base]
                if not after:
                    print(f"{n + 1:3d} {path.name}: no decision within the clip", flush=True)
                    continue
                latency = after[0][0] - onset
                gaps = np.diff([t for t, _, _ in polls if onset - 1 <= t <= after[0][0] + 0.1])
                results.append({"clip": path.name, "onset_after_play_s": onset - t_play, "latency_s": latency,
                                "poll_ms": float(1e3 * np.median(gaps)) if len(gaps) else None,
                                "floor_rms": floor})
                print(f"{n + 1:3d} {path.name}: first decision {1e3 * latency:6.0f} ms after onset "
                      f"(onset {1e3 * (onset - t_play):.0f} ms after play)", flush=True)
                blocks[:] = [(t, b) for t, b in blocks if t > time.monotonic() - 10]
    finally:
        stop.set()
        poller.join(timeout=2)
        swd.close()

    if results:
        lat = np.array([r["latency_s"] for r in results])
        poll_ms = np.median([r["poll_ms"] for r in results if r["poll_ms"]])
        print(f"\n{len(lat)} trials: median {np.median(lat):.2f} s, "
              f"range {lat.min():.2f}-{lat.max():.2f} s, 10th-90th {np.percentile(lat, 10):.2f}-"
              f"{np.percentile(lat, 90):.2f} s; polling every {poll_ms:.0f} ms")
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(json.dumps(results, indent=1))
        print(f"saved {args.log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
