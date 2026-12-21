import numpy as np
import onnxruntime
import warnings
from typing import List


class OnnxWrapper:

    def __init__(self, path, force_onnx_cpu=False):
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1

        if force_onnx_cpu and 'CPUExecutionProvider' in onnxruntime.get_available_providers():
            self.session = onnxruntime.InferenceSession(path, providers=['CPUExecutionProvider'], sess_options=opts)
        else:
            self.session = onnxruntime.InferenceSession(path, sess_options=opts)

        self.reset_states()
        if '16k' in path:
            warnings.warn('This model support only 16000 sampling rate!')
            self.sample_rates = [16000]
        else:
            self.sample_rates = [8000, 16000]

    def _validate_input(self, x, sr: int):
        if x.ndim == 1:
            x = x[np.newaxis, :]
        if x.ndim > 2:
            raise ValueError(f"Too many dimensions for input audio chunk {x.ndim}")

        if sr != 16000 and (sr % 16000 == 0):
            step = sr // 16000
            x = x[:, ::step]
            sr = 16000

        if sr not in self.sample_rates:
            raise ValueError(f"Supported sampling rates: {self.sample_rates} (or multiply of 16000)")
        if sr / x.shape[1] > 31.25:
            raise ValueError("Input audio chunk is too short")

        return x, sr

    def reset_states(self, batch_size=1):
        self._state = np.zeros((2, batch_size, 128), dtype=np.float32)
        self._context = np.zeros(0, dtype=np.float32)
        self._last_sr = 0
        self._last_batch_size = 0

    def __call__(self, x, sr: int):
        x, sr = self._validate_input(x, sr)
        num_samples = 512 if sr == 16000 else 256

        if x.shape[-1] != num_samples:
            raise ValueError(f"Provided number of samples is {x.shape[-1]} (Supported values: 256 for 8000 sample rate, 512 for 16000)")

        batch_size = x.shape[0]
        context_size = 64 if sr == 16000 else 32

        if not self._last_batch_size:
            self.reset_states(batch_size)
        if (self._last_sr) and (self._last_sr != sr):
            self.reset_states(batch_size)
        if (self._last_batch_size) and (self._last_batch_size != batch_size):
            self.reset_states(batch_size)

        if not len(self._context):
            self._context = np.zeros((batch_size, context_size), dtype=np.float32)

        out, self._state, self._context = self.run_batch(x, self._state, self._context, sr)
        self._last_sr = sr
        self._last_batch_size = batch_size

        return out

    def run_batch(self, x, state, context, sr: int):
        """Stateless batched inference primitive — used by __call__ and by VADBatcher
        (which runs MANY streams in ONE session.run per cycle while keeping per-stream
        state externally). x: [B, num_samples] raw window; state: [2, B, 128];
        context: [B, context_size]. Returns (probs [B, 1], new_state, new_context)."""
        xc = np.concatenate([context, x], axis=1)
        out, new_state = self.session.run(
            None, {'input': xc, 'state': state, 'sr': np.array(sr, dtype='int64')})
        new_context = xc[..., -context.shape[1]:]
        return out, new_state, new_context

    def audio_forward(self, x, sr: int):
        outs = []
        x, sr = self._validate_input(x, sr)
        self.reset_states()
        num_samples = 512 if sr == 16000 else 256

        if x.shape[1] % num_samples:
            pad_num = num_samples - (x.shape[1] % num_samples)
            x = np.pad(x, ((0, 0), (0, pad_num)), mode='constant', constant_values=0.0)

        for i in range(0, x.shape[1], num_samples):
            wavs_batch = x[:, i:i+num_samples]
            out_chunk = self.__call__(wavs_batch, sr)
            outs.append(out_chunk)

        stacked = np.concatenate(outs, axis=1)
        return stacked


class VADIterator:
    def __init__(self,
                 model,
                 threshold: float = 0.5,
                 sampling_rate: int = 16000,
                 min_silence_duration_ms: int = 100,
                 speech_pad_ms: int = 30
                 ):
        """
        Class for stream imitation

        Parameters
        ----------
        model: preloaded .onnx silero VAD model

        threshold: float (default - 0.5)
            Speech threshold. Silero VAD outputs speech probabilities for each audio chunk,
            probabilities ABOVE this value are considered as SPEECH.
            It is better to tune this parameter for each dataset separately,
            but "lazy" 0.5 is pretty good for most datasets.

        sampling_rate: int (default - 16000)
            Currently silero VAD models support 8000 and 16000 sample rates

        min_silence_duration_ms: int (default - 100 milliseconds)
            In the end of each speech chunk wait for min_silence_duration_ms before separating it

        speech_pad_ms: int (default - 30 milliseconds)
            Final speech chunks are padded by speech_pad_ms each side
        """

        self.model = model
        self.threshold = threshold
        self.sampling_rate = sampling_rate

        if sampling_rate not in [8000, 16000]:
            raise ValueError('VADIterator does not support sampling rates other than [8000, 16000]')

        self.min_silence_samples = sampling_rate * min_silence_duration_ms / 1000
        self.speech_pad_samples = sampling_rate * speech_pad_ms / 1000
        self.reset_states()

    def reset_states(self):
        self.model.reset_states()
        self.triggered = False
        self.temp_end = 0
        self.current_sample = 0

    def __call__(self, x, return_seconds=False, time_resolution: int = 1):
        """
        x: np.ndarray
            audio chunk (see examples in repo)

        return_seconds: bool (default - False)
            whether return timestamps in seconds (default - samples)

        time_resolution: int (default - 1)
            time resolution of speech coordinates when requested as seconds
        """

        if not isinstance(x, np.ndarray):
            try:
                x = np.array(x, dtype=np.float32)
            except:
                raise TypeError("Audio cannot be casted to numpy array. Cast it manually")

        window_size_samples = len(x[0]) if x.ndim == 2 else len(x)
        self.current_sample += window_size_samples

        speech_prob = self.model(x, self.sampling_rate).item()

        if (speech_prob >= self.threshold) and self.temp_end:
            self.temp_end = 0

        if (speech_prob >= self.threshold) and not self.triggered:
            self.triggered = True
            speech_start = max(0, self.current_sample - self.speech_pad_samples - window_size_samples)
            return {'start': int(speech_start) if not return_seconds else round(speech_start / self.sampling_rate, time_resolution)}

        if (speech_prob < self.threshold - 0.15) and self.triggered:
            if not self.temp_end:
                self.temp_end = self.current_sample
            if self.current_sample - self.temp_end < self.min_silence_samples:
                return None
            else:
                speech_end = self.temp_end + self.speech_pad_samples - window_size_samples
                self.temp_end = 0
                self.triggered = False
                return {'end': int(speech_end) if not return_seconds else round(speech_end / self.sampling_rate, time_resolution)}

        return None


def get_speech_timestamps(audio: np.ndarray,
                          model,
                          threshold: float = 0.5,
                          sampling_rate: int = 16000,
                          min_speech_duration_ms: int = 250,
                          max_speech_duration_s: float = float('inf'),
                          min_silence_duration_ms: int = 100,
                          speech_pad_ms: int = 30,
                          return_seconds: bool = False,
                          time_resolution: int = 1,
                          progress_tracking_callback=None,
                          neg_threshold: float = None,
                          min_silence_at_max_speech: int = 98,
                          use_max_poss_sil_at_max_speech: bool = True):
    """
    Split long audios into speech chunks using silero VAD.

    Parameters
    ----------
    audio: np.ndarray, one dimensional float array
    model: preloaded .onnx silero VAD model
    threshold: float (default - 0.5)
    sampling_rate: int (default - 16000)
    min_speech_duration_ms: int (default - 250 milliseconds)
    max_speech_duration_s: float (default - inf)
    min_silence_duration_ms: int (default - 100 milliseconds)
    speech_pad_ms: int (default - 30 milliseconds)
    return_seconds: bool (default - False)
    time_resolution: int (default - 1)
    progress_tracking_callback: Callable[[float], None] (default - None)
    neg_threshold: float (default = threshold - 0.15)
    min_silence_at_max_speech: int (default - 98ms)
    use_max_poss_sil_at_max_speech: bool (default - True)

    Returns
    ----------
    speeches: list of dicts
        list containing ends and beginnings of speech chunks (samples or seconds based on return_seconds)
    """
    if not isinstance(audio, np.ndarray):
        try:
            audio = np.array(audio, dtype=np.float32)
        except:
            raise TypeError("Audio cannot be casted to numpy array. Cast it manually")

    if len(audio.shape) > 1:
        for i in range(len(audio.shape)):
            audio = audio.squeeze(0)  # np.squeeze with axis
        audio = audio.squeeze()
        if len(audio.shape) > 1:
            raise ValueError("More than one dimension in audio. Are you trying to process audio with 2 channels?")

    if sampling_rate > 16000 and (sampling_rate % 16000 == 0):
        step = sampling_rate // 16000
        sampling_rate = 16000
        audio = audio[::step]
        warnings.warn('Sampling rate is a multiply of 16000, casting to 16000 manually!')
    else:
        step = 1

    if sampling_rate not in [8000, 16000]:
        raise ValueError("Currently silero VAD models support 8000 and 16000 (or multiply of 16000) sample rates")

    window_size_samples = 512 if sampling_rate == 16000 else 256

    model.reset_states()
    min_speech_samples = sampling_rate * min_speech_duration_ms / 1000
    speech_pad_samples = sampling_rate * speech_pad_ms / 1000
    max_speech_samples = sampling_rate * max_speech_duration_s - window_size_samples - 2 * speech_pad_samples
    min_silence_samples = sampling_rate * min_silence_duration_ms / 1000
    min_silence_samples_at_max_speech = sampling_rate * min_silence_at_max_speech / 1000

    audio_length_samples = len(audio)

    speech_probs = []
    for current_start_sample in range(0, audio_length_samples, window_size_samples):
        chunk = audio[current_start_sample: current_start_sample + window_size_samples]
        if len(chunk) < window_size_samples:
            chunk = np.pad(chunk, (0, int(window_size_samples - len(chunk))), mode='constant', constant_values=0.0)
        speech_prob = model(chunk, sampling_rate).item()
        speech_probs.append(speech_prob)
        progress = current_start_sample + window_size_samples
        if progress > audio_length_samples:
            progress = audio_length_samples
        progress_percent = (progress / audio_length_samples) * 100
        if progress_tracking_callback:
            progress_tracking_callback(progress_percent)

    triggered = False
    speeches = []
    current_speech = {}

    if neg_threshold is None:
        neg_threshold = max(threshold - 0.15, 0.01)
    temp_end = 0
    prev_end = next_start = 0
    possible_ends = []

    for i, speech_prob in enumerate(speech_probs):
        cur_sample = window_size_samples * i

        if (speech_prob >= threshold) and temp_end:
            sil_dur = cur_sample - temp_end
            if sil_dur > min_silence_samples_at_max_speech:
                possible_ends.append((temp_end, sil_dur))
            temp_end = 0
            if next_start < prev_end:
                next_start = cur_sample

        if (speech_prob >= threshold) and not triggered:
            triggered = True
            current_speech['start'] = cur_sample
            continue

        if triggered and (cur_sample - current_speech['start'] > max_speech_samples):
            if use_max_poss_sil_at_max_speech and possible_ends:
                prev_end, dur = max(possible_ends, key=lambda x: x[1])
                current_speech['end'] = prev_end
                speeches.append(current_speech)
                current_speech = {}
                next_start = prev_end + dur

                if next_start < prev_end + cur_sample:
                    current_speech['start'] = next_start
                else:
                    triggered = False
                prev_end = next_start = temp_end = 0
                possible_ends = []
            else:
                if prev_end:
                    current_speech['end'] = prev_end
                    speeches.append(current_speech)
                    current_speech = {}
                    if next_start < prev_end:
                        triggered = False
                    else:
                        current_speech['start'] = next_start
                    prev_end = next_start = temp_end = 0
                    possible_ends = []
                else:
                    current_speech['end'] = cur_sample
                    speeches.append(current_speech)
                    current_speech = {}
                    prev_end = next_start = temp_end = 0
                    triggered = False
                    possible_ends = []
                    continue

        if (speech_prob < neg_threshold) and triggered:
            if not temp_end:
                temp_end = cur_sample
            sil_dur_now = cur_sample - temp_end

            if not use_max_poss_sil_at_max_speech and sil_dur_now > min_silence_samples_at_max_speech:
                prev_end = temp_end

            if sil_dur_now < min_silence_samples:
                continue
            else:
                current_speech['end'] = temp_end
                if (current_speech['end'] - current_speech['start']) > min_speech_samples:
                    speeches.append(current_speech)
                current_speech = {}
                prev_end = next_start = temp_end = 0
                triggered = False
                possible_ends = []
                continue

    if current_speech and (audio_length_samples - current_speech['start']) > min_speech_samples:
        current_speech['end'] = audio_length_samples
        speeches.append(current_speech)

    for i, speech in enumerate(speeches):
        if i == 0:
            speech['start'] = int(max(0, speech['start'] - speech_pad_samples))
        if i != len(speeches) - 1:
            silence_duration = speeches[i+1]['start'] - speech['end']
            if silence_duration < 2 * speech_pad_samples:
                speech['end'] += int(silence_duration // 2)
                speeches[i+1]['start'] = int(max(0, speeches[i+1]['start'] - silence_duration // 2))
            else:
                speech['end'] = int(min(audio_length_samples, speech['end'] + speech_pad_samples))
                speeches[i+1]['start'] = int(max(0, speeches[i+1]['start'] - speech_pad_samples))
        else:
            speech['end'] = int(min(audio_length_samples, speech['end'] + speech_pad_samples))

    if return_seconds:
        audio_length_seconds = audio_length_samples / sampling_rate
        for speech_dict in speeches:
            speech_dict['start'] = max(round(speech_dict['start'] / sampling_rate, time_resolution), 0)
            speech_dict['end'] = min(round(speech_dict['end'] / sampling_rate, time_resolution), audio_length_seconds)
    elif step > 1:
        for speech_dict in speeches:
            speech_dict['start'] *= step
            speech_dict['end'] *= step

    return speeches


def collect_chunks(tss: List[dict],
                   wav: np.ndarray,
                   seconds: bool = False,
                   sampling_rate: int = None) -> np.ndarray:
    if seconds and not sampling_rate:
        raise ValueError('sampling_rate must be provided when seconds is True')

    chunks = []
    _tss = _seconds_to_samples_tss(tss, sampling_rate) if seconds else tss

    for i in _tss:
        chunks.append(wav[i['start']:i['end']])

    return np.concatenate(chunks)


def _seconds_to_samples_tss(tss: List[dict], sampling_rate: int) -> List[dict]:
    return [{
        'start': round(crd['start'] * sampling_rate),
        'end': round(crd['end'] * sampling_rate)
    } for crd in tss]


class VADBatcher:
    """Stream-imitation VAD for MANY concurrent streams with ONE batched
    session.run per cycle — collapsing N independent per-stream inferences (each
    ~0.17 ms of fixed overhead) into a single call, while keeping per-stream LSTM
    state. Produces the SAME speech start/end events as a per-stream VADIterator
    (verified bit-identical), but scales to ~hundreds of streams on one CPU core.

    Per-stream thresholding mirrors VADIterator exactly. Usage:
        b = VADBatcher(load_silero_vad(), sampling_rate=8000)
        b.add(sid)                                   # register a stream
        events = b.process({sid: window_256})        # one batched cycle -> {sid: {'start'|'end': t}}
        b.remove(sid)                                # on stream close
    """

    def __init__(self, model, threshold: float = 0.5, sampling_rate: int = 16000,
                 min_silence_duration_ms: int = 100, speech_pad_ms: int = 30):
        if sampling_rate not in [8000, 16000]:
            raise ValueError('VADBatcher supports only [8000, 16000] sampling rates')
        self.model = model
        self.threshold = threshold
        self.sampling_rate = sampling_rate
        self.window = 512 if sampling_rate == 16000 else 256
        self.context_size = 64 if sampling_rate == 16000 else 32
        self.min_silence_samples = sampling_rate * min_silence_duration_ms / 1000
        self.speech_pad_samples = sampling_rate * speech_pad_ms / 1000
        self._streams: dict = {}

    def _new_state(self, min_silence_samples=None) -> dict:
        return {'state': np.zeros((2, 1, 128), dtype=np.float32),
                'context': np.zeros((1, self.context_size), dtype=np.float32),
                'triggered': False, 'temp_end': 0, 'current_sample': 0,
                # per-stream silence-before-speech-end; falls back to the batcher default
                'min_silence_samples': self.min_silence_samples if min_silence_samples is None
                else min_silence_samples}

    def add(self, sid, min_silence_ms=None) -> None:
        # Optional per-stream min-silence (e.g. per-model endpointing tightness): the
        # speech-end gate in _step uses the stream's own value, not the batcher default.
        mss = None if min_silence_ms is None else self.sampling_rate * min_silence_ms / 1000
        self._streams[sid] = self._new_state(mss)

    def remove(self, sid) -> None:
        self._streams.pop(sid, None)

    def __contains__(self, sid) -> bool:
        return sid in self._streams

    def __len__(self) -> int:
        return len(self._streams)

    def process(self, windows: dict, return_seconds: bool = False, time_resolution: int = 1) -> dict:
        """windows: {sid: np.ndarray[window]} for the streams with a fresh window
        this cycle. Runs ONE batched inference, advances per-stream state, and
        returns {sid: event} for streams that crossed a speech start/end boundary."""
        sids = [s for s in windows if s in self._streams]
        if not sids:
            return {}
        x = np.stack([np.asarray(windows[s], dtype=np.float32).reshape(-1) for s in sids])
        if x.shape[1] != self.window:
            raise ValueError(f"expected window of {self.window} samples, got {x.shape[1]}")
        state = np.concatenate([self._streams[s]['state'] for s in sids], axis=1)      # [2, K, 128]
        context = np.concatenate([self._streams[s]['context'] for s in sids], axis=0)  # [K, ctx]
        out, new_state, new_context = self.model.run_batch(x, state, context, self.sampling_rate)
        probs = np.asarray(out).reshape(-1)
        events = {}
        for i, s in enumerate(sids):
            st = self._streams[s]
            st['state'] = new_state[:, i:i + 1, :]
            st['context'] = new_context[i:i + 1, :]
            ev = self._step(st, float(probs[i]), return_seconds, time_resolution)
            if ev is not None:
                events[s] = ev
        return events

    def _step(self, st: dict, speech_prob: float, return_seconds: bool, time_resolution: int):
        # Mirrors VADIterator.__call__ thresholding, per stream.
        st['current_sample'] += self.window
        if (speech_prob >= self.threshold) and st['temp_end']:
            st['temp_end'] = 0
        if (speech_prob >= self.threshold) and not st['triggered']:
            st['triggered'] = True
            speech_start = max(0, st['current_sample'] - self.speech_pad_samples - self.window)
            return {'start': int(speech_start) if not return_seconds
                    else round(speech_start / self.sampling_rate, time_resolution)}
        if (speech_prob < self.threshold - 0.15) and st['triggered']:
            if not st['temp_end']:
                st['temp_end'] = st['current_sample']
            if st['current_sample'] - st['temp_end'] < st['min_silence_samples']:
                return None
            speech_end = st['temp_end'] + self.speech_pad_samples - self.window
            st['temp_end'] = 0
            st['triggered'] = False
            return {'end': int(speech_end) if not return_seconds
                    else round(speech_end / self.sampling_rate, time_resolution)}
        return None
