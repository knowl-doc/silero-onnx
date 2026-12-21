"""Per-stream min_silence: a stream added with a shorter min_silence_ms must emit
its speech-end sooner than one on the batcher default, given identical audio."""
from silero_onnx.utils_vad import VADBatcher


def _end_call(b, sid):
    """Feed 1 speech window then silence; return the step index at which 'end' fires."""
    b._step(b._streams[sid], 0.9, False, 1)                 # trigger speech
    for n in range(2, 60):
        ev = b._step(b._streams[sid], 0.1, False, 1)        # silence
        if ev and "end" in ev:
            return n
    return None


def test_per_stream_min_silence_overrides_default():
    b = VADBatcher(model=None, sampling_rate=8000, min_silence_duration_ms=300)  # default 300ms
    b.add("deflt")                       # -> 2400 samples (300ms @ 8k)
    b.add("fast", min_silence_ms=100)    # -> 800 samples  (100ms @ 8k)
    assert b._streams["deflt"]["min_silence_samples"] == 2400
    assert b._streams["fast"]["min_silence_samples"] == 800
    fast_end = _end_call(b, "fast")
    deflt_end = _end_call(b, "deflt")
    assert fast_end is not None and deflt_end is not None
    assert fast_end < deflt_end          # shorter min_silence -> earlier end
    assert fast_end == 6 and deflt_end == 12   # exact windows (256-sample @ 8k)


def test_default_add_backward_compatible():
    b = VADBatcher(model=None, sampling_rate=8000, min_silence_duration_ms=100)
    b.add("x")
    assert b._streams["x"]["min_silence_samples"] == b.min_silence_samples == 800
