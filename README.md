# silero-onnx

## Install

```bash
pip install silero-onnx-batched
```

Minimal ONNX-only [Silero VAD](https://github.com/snakers4/silero-vad) — no PyTorch dependency.

Designed for lightweight, real-time voice activity detection on servers and edge devices where pulling in torch is undesirable.

## Dependencies

- `numpy`
- `onnxruntime`

That's it. No torch, no torchaudio.

## Installation

```bash
pip install -e .
```

## Quick start

### Stream / real-time VAD (VADIterator)

```python
import numpy as np
from silero_onnx import load_silero_vad, VADIterator

model = load_silero_vad()
vad = VADIterator(model, sampling_rate=16000)

# Feed 512-sample chunks (16 kHz) as they arrive from your audio source
chunk = np.frombuffer(audio_bytes, dtype=np.float32)
event = vad(chunk)

if event and "start" in event:
    print(f"Speech started at sample {event['start']}")
elif event and "end" in event:
    print(f"Speech ended at sample {event['end']}")
```

### Batch timestamps (get_speech_timestamps)

```python
import numpy as np
from silero_onnx import load_silero_vad, get_speech_timestamps

model = load_silero_vad()
audio = np.zeros(16000, dtype=np.float32)  # your audio array
timestamps = get_speech_timestamps(audio, model, sampling_rate=16000)
# [{'start': 1234, 'end': 5678}, ...]
```

### WAV file example

```bash
python example_vad.py path/to/audio.wav
python example_vad.py path/to/audio.wav --threshold 0.3
```

## API reference

### `load_silero_vad(opset_version=16)`

Load the bundled ONNX model. Returns an `OnnxWrapper` instance.

### `VADIterator(model, threshold=0.5, sampling_rate=16000, min_silence_duration_ms=100, speech_pad_ms=30)`

Streaming VAD. Call with a numpy array chunk (512 samples at 16 kHz, 256 at 8 kHz). Returns `{'start': sample}`, `{'end': sample}`, or `None`.

- `reset_states()` — reset between audio streams.

### `get_speech_timestamps(audio, model, ...)`

Process a full audio array and return a list of `{'start': ..., 'end': ...}` dicts. Supports all the same tuning parameters as the original silero-vad (threshold, min_speech_duration_ms, max_speech_duration_s, etc.).

### `collect_chunks(tss, wav)`

Extract and concatenate speech segments from an audio array given timestamp dicts.

## Supported sample rates

- **16000 Hz** (512-sample windows)
- **8000 Hz** (256-sample windows)
- Multiples of 16000 are automatically decimated to 16000.

## License

MIT — same as the original [silero-vad](https://github.com/snakers4/silero-vad). The ONNX model file is copied from the original repository and is subject to its [license terms](https://github.com/snakers4/silero-vad/blob/master/LICENSE).
