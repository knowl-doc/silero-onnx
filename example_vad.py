"""
Example: Read a local WAV file and use VADIterator to detect speech start/end events.

Usage:
    python example_vad.py path/to/audio.wav
    python example_vad.py path/to/audio.wav --sample-rate 8000
"""

import argparse
import wave
import numpy as np
from silero_onnx import load_silero_vad, VADIterator


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """Read a WAV file and return (samples_float32, sample_rate)."""
    with wave.open(path, "rb") as wf:
        assert wf.getsampwidth() == 2, "Only 16-bit WAV files are supported"
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    # Mix to mono if stereo
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    return samples, sample_rate


def main():
    parser = argparse.ArgumentParser(description="Silero VAD events from a WAV file")
    parser.add_argument("wav", help="Path to a 16-bit WAV file")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--sample-rate", type=int, default=None,
                        help="Override sample rate (default: use WAV header)")
    args = parser.parse_args()

    audio, file_sr = read_wav(args.wav)
    sr = args.sample_rate or file_sr

    # Resample if needed (simple decimation for multiples of 16000)
    if sr != file_sr:
        if file_sr % sr == 0:
            audio = audio[:: file_sr // sr]
        else:
            raise ValueError(f"Cannot resample {file_sr} -> {sr}. Provide a WAV at {sr} Hz.")

    if sr not in (8000, 16000):
        if sr > 16000 and sr % 16000 == 0:
            audio = audio[:: sr // 16000]
            sr = 16000
        else:
            raise ValueError(f"Unsupported sample rate {sr}. Use 8000 or 16000 (or a multiple of 16000).")

    window_size = 512 if sr == 16000 else 256

    model = load_silero_vad()
    vad = VADIterator(model, threshold=args.threshold, sampling_rate=sr)

    print(f"Processing {args.wav}  ({len(audio) / sr:.1f}s, {sr} Hz)\n")

    for i in range(0, len(audio), window_size):
        chunk = audio[i : i + window_size]
        if len(chunk) < window_size:
            chunk = np.pad(chunk, (0, window_size - len(chunk)))

        event = vad(chunk)
        if event is not None:
            sample = list(event.values())[0]
            ts = sample / sr
            kind = "START" if "start" in event else "END"
            print(f"  Speech {kind:5s}  at {ts:7.2f}s  (sample {sample})")

    print("\nDone.")


if __name__ == "__main__":
    main()
