# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["numpy", "scipy", "soundfile"]
# ///
"""Cuts one long reference recording (e.g. a phone next to the board) into the
replayed clips, so the same 400 VoxCeleb1 clips can be scored through a second
microphone in the same room, from the same loudspeaker, at the same time.

tools/host/vox_replay.py --beep starts the session with a 1 kHz beep and writes
schedule.json (each clip's start in seconds after the beep, on the Mac's clock).
This script finds the beep in the recording, then finds each clip near its
scheduled time by cross-correlation with the original file, following the
drift between the recorder's clock and the Mac's, and writes the clips with the
board replay's file names.

Usage:
  uv run tools/host/phone_split.py ~/Downloads/recording.m4a
"""

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import scipy.signal
import soundfile as sf

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_VOX = _ROOT / "data" / "voxceleb" / "wav"
_RATE = 16000


def load_16k(path: pathlib.Path) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        wav = pathlib.Path(tmp) / "x.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(_RATE), str(wav)],
                       check=True)
        audio, _ = sf.read(str(wav), dtype="float64")
    return audio


def find_beep(audio: np.ndarray, search_s: float) -> float:
    t = np.arange(int(0.5 * _RATE)) / _RATE
    tone = np.exp(2j * np.pi * 1000 * t)
    seg = audio[: int(search_s * _RATE)]
    response = np.abs(scipy.signal.fftconvolve(seg, np.conj(tone[::-1]), mode="valid"))
    start = int(np.argmax(response))
    print(f"beep at {start / _RATE:.3f} s in the recording (peak {response[start] / np.median(response):.0f}x median)")
    return start / _RATE


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=pathlib.Path)
    parser.add_argument("--schedule", type=pathlib.Path, default=_ROOT / "recordings" / "vox_replay_phone" / "schedule.json")
    parser.add_argument("--out", type=pathlib.Path, default=_ROOT / "recordings" / "vox_replay_phonemic")
    parser.add_argument("--search", type=float, default=1.0, help="Seconds either side of the expected start")
    args = parser.parse_args()

    audio = load_16k(args.recording)
    print(f"{args.recording.name}: {len(audio) / _RATE / 60:.1f} min")
    schedule = json.loads(args.schedule.read_text())
    beep = find_beep(audio, search_s=300)
    args.out.mkdir(parents=True, exist_ok=True)

    drift = 0.0  # Seconds the recorder runs ahead of the schedule, tracked clip to clip.
    peaks, offsets = [], []
    for i, item in enumerate(schedule):
        original, rate = sf.read(str(_VOX / item["clip"]), dtype="float64")
        assert rate == _RATE
        expected = beep + item["start_s"] + drift
        lo = int(max(0, (expected - args.search) * _RATE))
        hi = int((expected + args.search) * _RATE) + 3 * _RATE
        window = audio[lo:hi]
        ref = original[: 3 * _RATE]
        if len(window) < len(ref):
            print(f"  {item['clip']}: recording ends early; stopping")
            break
        corr = scipy.signal.correlate(window, ref, mode="valid", method="fft")
        lag = int(np.argmax(np.abs(corr)))
        peak = abs(corr[lag]) / (np.linalg.norm(ref) * np.linalg.norm(window[lag : lag + len(ref)]) + 1e-9)
        start = lo + lag
        clip = audio[start : start + len(original)]
        if len(clip) < len(original):
            print(f"  {item['clip']}: recording ends early; stopping")
            break
        offset = start / _RATE - beep - item["start_s"]
        if peak > 0.2:  # Only trust confident matches to update the drift.
            drift = offset
        peaks.append(float(peak))
        offsets.append(offset)
        sf.write(str(args.out / item["clip"].replace("/", "_")),
                 np.clip(np.round(clip * 32768), -32768, 32767).astype(np.int16), _RATE, subtype="PCM_16")
        if i % 50 == 0:
            print(f"  {i + 1}/{len(schedule)} {item['clip']}  offset {1e3 * offset:.0f} ms  match {peak:.2f}", flush=True)
    peaks = np.array(peaks)
    print(f"{len(peaks)} clips written to {args.out}; median match {np.median(peaks):.2f}, "
          f"{np.sum(peaks < 0.2)} below 0.2; offset drifted {1e3 * (offsets[-1] - offsets[0]):.0f} ms over the session")
    return 0


if __name__ == "__main__":
    sys.exit(main())
