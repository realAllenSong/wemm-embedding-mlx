"""Torch-free media loading and audio features for WeMM-Embedding-Omni, following Tencent's code step for step.

Upstream files (revision 027287f5) and what each function here mirrors:

- ``read_audio`` / ``soundfile_audio`` / ``pyav_audio``: media_loader.py ``decode_audio`` and its two readers.
  Native rate, channels averaged, then one resampling to 16 kHz with ``resample`` (a NumPy copy of
  ``torchaudio.functional.resample``: Hann-windowed sinc, width 6, roll-off 0.99). Upstream tries SoundFile, then
  TorchCodec, then PyAV; TorchCodec decodes the same native-rate samples PyAV does, so this port goes straight to PyAV
  for files libsndfile cannot read (m4a/aac, most video containers).
- ``whisper_features``: processing_wemm_embedding.py ``WhisperFeatureExtract`` + Transformers'
  ``WhisperFeatureExtractor`` (80 log-mel bins, 25 ms window, 10 ms hop, 30 s chunks, audio shorter than 1 s padded
  to 1 s). ``audio_tokens`` is its ``_compute_audio_length``: 150 tokens per started 30 s chunk.
- ``decode_video``: media_loader.py ``pyav_video`` (frames at 1 fps by source frame index, at most 64, evenly
  re-picked when there are more).
- ``decode_av``: decode_worker.py ``decode_media_pyav`` / ``decode_external_pyav`` with media_loader.py
  ``VideoAudioPolicy``: one window shared by both tracks, <= 1 fps and <= 64 frames, a joint 8192-token budget from
  which the audio's 150 tokens per 30 s are taken first, frames scaled by FFmpeg (bicubic) and audio resampled to mono
  16 kHz by FFmpeg, as upstream's PyAV decoder does. ``start``/``end`` restrict it to part of a file (used for search
  windows); upstream always takes the whole file.
"""
from __future__ import annotations

import io
import math
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

SAMPLE_RATE = 16000
CHUNK_SECONDS = 30
SECOND_PER_WINDOW = 0.2                       # config.audio_config.second_per_window: one audio token per 0.2 s
TOKENS_PER_CHUNK = CHUNK_SECONDS * round(1 / SECOND_PER_WINDOW)   # 150
MAX_AUDIO_SECONDS = 360                       # config.embedding_inference.max_audio_seconds
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".oga", ".opus", ".aif", ".aiff", ".caf", ".wma"}


def _need(module: str):
    try:
        return __import__(module)
    except ImportError as e:  # pragma: no cover - dependency missing
        raise ImportError(f"audio and video need `{module}`: pip install 'wemm-embedding-mlx' (it is a dependency); "
                          f"{e}") from e


def _source(value):
    if isinstance(value, (bytes, bytearray)):
        return io.BytesIO(bytes(value))
    return str(value)


# ----------------------------------------------------------------------------------------------- resampling
def _sinc_kernel(orig: int, new: int, width_zeros: int = 6, rolloff: float = 0.99):
    """torchaudio ``_get_sinc_resample_kernel`` (sinc_interp_hann), float32 like upstream's float32 waveforms."""
    base = min(orig, new) * rolloff
    width = math.ceil(width_zeros * orig / base)
    idx = np.arange(-width, width + orig, dtype=np.float32)[None, None] / np.float32(orig)
    t = np.arange(0, -new, -1, dtype=np.float32)[:, None, None] / np.float32(new) + idx
    t = (t * np.float32(base)).astype(np.float32)
    t = np.clip(t, -width_zeros, width_zeros)
    window = np.cos(t * np.float32(math.pi / width_zeros / 2)) ** 2
    t = t * np.float32(math.pi)
    scale = np.float32(base / orig)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(t == 0, np.float32(1.0), np.sin(t) / t).astype(np.float32)
    return (k * (window * scale)).astype(np.float32), width


def resample(wave: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """``torchaudio.functional.resample(wave, src_rate, dst_rate)`` with its defaults, for a 1-D float32 signal."""
    wave = np.asarray(wave, dtype=np.float32)
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("Audio sample rates must be positive")
    if src_rate == dst_rate:
        return wave
    g = math.gcd(int(src_rate), int(dst_rate))
    orig, new = int(src_rate) // g, int(dst_rate) // g
    kernel, width = _sinc_kernel(orig, new)                      # (new, 1, K)
    k = kernel[:, 0, :]
    padded = np.pad(wave, (width, width + orig))
    n_out = (padded.shape[0] - k.shape[1]) // orig + 1
    frames = np.lib.stride_tricks.as_strided(padded, shape=(n_out, k.shape[1]),
                                             strides=(padded.strides[0] * orig, padded.strides[0]))
    out = (frames @ k.T).astype(np.float32).reshape(-1)          # (n_out, new) -> interleaved
    target = math.ceil(new * wave.shape[0] / orig)
    return np.ascontiguousarray(out[:target])


# ----------------------------------------------------------------------------------------------- audio files
def soundfile_audio(source, sample_rate, max_seconds, start, end):
    sf = _need("soundfile")
    with sf.SoundFile(_source(source)) as handle:
        rate = int(handle.samplerate)
        begin = max(0.0, float(start or 0.0))
        stop = len(handle) / rate if end is None else min(len(handle) / rate, float(end))
        if max_seconds is not None:
            stop = min(stop, begin + float(max_seconds))
        if stop <= begin:
            raise ValueError("Empty requested audio range")
        first = min(len(handle), max(0, round(begin * rate)))
        handle.seek(first)
        count = min(len(handle) - first, math.ceil((stop - first / rate + 1) * rate))
        channels = handle.read(frames=count, dtype="float32", always_2d=True)
    wave = resample(channels.mean(axis=1), rate, sample_rate)
    wave = wave[:max(0, math.ceil((stop - first / rate) * sample_rate - 1e-6))]
    if not wave.size or not np.isfinite(wave).all():
        raise ValueError("Audio must contain finite, nonempty samples")
    return wave, first / rate


def pyav_audio(source, sample_rate, max_seconds, start, end):
    av = _need("av")
    pieces, first, cursor = [], None, None
    with av.open(_source(source)) as container:
        if not container.streams.audio:
            raise ValueError("No audio stream")
        stream = container.streams.audio[0]
        stream.codec_context.thread_count = 1
        rate = int(stream.codec_context.sample_rate)
        origin = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
        begin = origin if start is None else max(origin, float(start))
        stop = float("inf") if end is None else float(end)
        if max_seconds is not None:
            stop = min(stop, begin + float(max_seconds))
        planar = av.AudioResampler(format="fltp", layout=stream.layout.name, rate=rate)

        def consume(frame):
            nonlocal first, cursor
            point = float(frame.pts * frame.time_base) if frame.pts is not None else (cursor or origin)
            data = frame.to_ndarray()
            lo = max(0, math.ceil((begin - point) * rate - 1e-6))
            hi = data.shape[1] if not math.isfinite(stop) else min(data.shape[1], math.ceil((stop - point) * rate - 1e-6))
            if hi <= lo:
                return
            actual = point + lo / rate
            if cursor is not None and abs(actual - cursor) > .002:
                raise ValueError("Audio PTS discontinuity")
            if first is None:
                first = actual
            pieces.append(data[:, lo:hi].copy())
            cursor = point + hi / rate

        for frame in container.decode(stream):
            if frame.pts is not None and float(frame.pts * frame.time_base) >= stop:
                break
            for output in planar.resample(frame):
                consume(output)
        for output in planar.resample(None):
            consume(output)
    if not pieces:
        raise ValueError("Empty requested audio range")
    wave = resample(np.concatenate(pieces, axis=1).mean(axis=0), rate, sample_rate)
    if not wave.size or not np.isfinite(wave).all():
        raise ValueError("Audio must contain finite, nonempty samples")
    return wave, first


def read_audio(source, sample_rate: int = SAMPLE_RATE, max_seconds: float | None = MAX_AUDIO_SECONDS,
               start: float | None = None, end: float | None = None) -> tuple[np.ndarray, dict]:
    """Mono float32 at ``sample_rate`` and {decoder, start_seconds}. SoundFile first (wav, flac, mp3, ogg...), PyAV
    for anything else FFmpeg can open (m4a/aac, the soundtrack of a video file)."""
    errors = []
    for name, fn in (("SoundFile", soundfile_audio), ("PyAV", pyav_audio)):
        try:
            wave, pts = fn(source, sample_rate, max_seconds, start, end)
            return wave, {"decoder": name, "start_seconds": float(pts or 0.0), "seconds": len(wave) / sample_rate}
        except ImportError:
            raise
        except Exception as e:  # noqa: BLE001 - try the next decoder, as upstream's decode_chain does
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")
    raise ValueError("cannot decode audio: " + " | ".join(errors))


def audio_duration(path) -> float:
    """Length in seconds of the first audio track (header only when possible)."""
    try:
        sf = _need("soundfile")
        with sf.SoundFile(str(path)) as h:
            return len(h) / h.samplerate
    except Exception:  # noqa: BLE001
        av = _need("av")
        with av.open(str(path)) as c:
            if not c.streams.audio:
                raise ValueError(f"no audio track in {path}")
            s = c.streams.audio[0]
            if s.duration is not None:
                return float(s.duration * s.time_base)
            if c.duration is not None:
                return c.duration / 1_000_000
        raise ValueError(f"cannot read the length of {path}")


# ----------------------------------------------------------------------------------------------- log-mel
def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    mel = 3.0 * f / 200.0
    log = f >= 1000.0
    return np.where(log, 15.0 + np.log(np.maximum(f, 1e-12) / 1000.0) * (27.0 / np.log(6.4)), mel)


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f = 200.0 * m / 3.0
    log = m >= 15.0
    return np.where(log, 1000.0 * np.exp(np.log(6.4) / 27.0 * (m - 15.0)), f)


def mel_filters(n_mels: int = 80, n_fft: int = 400, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Transformers ``mel_filter_bank(201, 80, 0, 8000, 16000, norm="slaney", mel_scale="slaney")``: (201, 80)."""
    n_bins = 1 + n_fft // 2
    mel_freqs = np.linspace(_hz_to_mel(0.0), _hz_to_mel(8000.0), n_mels + 2)
    filter_freqs = _mel_to_hz(mel_freqs)
    fft_freqs = np.linspace(0, sr // 2, n_bins)
    diff = np.diff(filter_freqs)
    slopes = filter_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    return fb * (2.0 / (filter_freqs[2:n_mels + 2] - filter_freqs[:n_mels]))[None, :]


_MEL = None
_HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)).astype(np.float32)   # torch.hann_window(400), periodic


def log_mel(chunk: np.ndarray) -> np.ndarray:
    """One 30 s chunk (zero-padded to 480000 samples) -> (80, 3000) float32, Transformers' torch path."""
    global _MEL
    if _MEL is None:
        _MEL = mel_filters().astype(np.float32)
    n = SAMPLE_RATE * CHUNK_SECONDS
    x = np.zeros(n, np.float32)
    x[:min(n, len(chunk))] = chunk[:n]
    x = np.pad(x, (200, 200), mode="reflect")                     # center=True, pad_mode="reflect"
    frames = np.lib.stride_tricks.as_strided(x, shape=(1 + n // 160, 400), strides=(x.strides[0] * 160, x.strides[0]))
    spec = np.fft.rfft(frames * _HANN, axis=-1)                    # (3001, 201)
    mag = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2)[:-1]   # drop the last frame
    mel = (mag @ _MEL).T                                           # (80, 3000)
    logm = np.log10(np.maximum(mel, 1e-10))
    logm = np.maximum(logm, logm.max() - 8.0)
    return ((logm + 4.0) / 4.0).astype(np.float32)


def audio_tokens(num_samples: int) -> int:
    """Audio placeholder tokens for a waveform: 150 per started 30 s chunk."""
    n = SAMPLE_RATE * CHUNK_SECONDS
    return int(math.ceil(max(1, num_samples) / n) * TOKENS_PER_CHUNK)


def whisper_features(wave: np.ndarray) -> tuple[np.ndarray, int]:
    """(chunks, 80, 3000) float32 log-mel features and the number of audio tokens they become."""
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    if wave.size == 0:
        wave = np.zeros(1, np.float32)
    length = audio_tokens(wave.shape[0])
    if wave.shape[0] < SAMPLE_RATE:
        wave = np.pad(wave, (0, SAMPLE_RATE - wave.shape[0]))
    n = SAMPLE_RATE * CHUNK_SECONDS
    feats = np.stack([log_mel(wave[o:o + n]) for o in range(0, wave.shape[0], n)])
    return feats, length


# ----------------------------------------------------------------------------------------------- video
def smart_resize(height, width, factor=32, min_pixels=None, max_pixels=None):
    max_pixels = max_pixels if max_pixels is not None else 16384 * factor ** 2
    min_pixels = min_pixels if min_pixels is not None else 4 * factor ** 2
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h, w = math.floor(height / beta / factor) * factor, math.floor(width / beta / factor) * factor
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h, w


def decode_video(source, max_frames: int = 64, fps: float = 1.0) -> tuple[list, dict]:
    """media_loader.pyav_video: frames picked by source frame index at ``fps`` (at most ``max_frames``, else evenly
    re-picked), as PIL RGB images at the source size, with their timestamps (index / source fps)."""
    av = _need("av")
    if max_frames < 1 or fps <= 0:
        raise ValueError("Invalid video sampling options")

    def open_video(container):
        if not container.streams.video:
            raise ValueError("No video stream")
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        return stream

    with av.open(_source(source)) as container:
        stream = open_video(container)
        total, source_fps = int(stream.frames or 0), float(stream.average_rate or 0)
    if not total or not (np.isfinite(source_fps) and source_fps > 0):
        first = last = None
        total = 0
        with av.open(_source(source)) as container:
            for frame in container.decode(open_video(container)):
                if frame.pts is not None:
                    last = float(frame.pts * frame.time_base)
                    if total == 0:
                        first = last
                total += 1
        if not total:
            raise ValueError("Video has no decodable frames")
        if not (np.isfinite(source_fps) and source_fps > 0):
            if total < 2 or first is None or last is None or last <= first:
                raise ValueError("Missing verifiable source FPS")
            source_fps = (total - 1) / (last - first)

    def sample(count):
        indices = range(0, count, max(1, round(source_fps / fps)))
        if len(indices) > max_frames:
            indices = [round(i / max(1, max_frames - 1) * (count - 1)) for i in range(max_frames)]
        wanted, pictures, actual = set(indices), {}, 0
        with av.open(_source(source)) as container:
            for index, frame in enumerate(container.decode(open_video(container))):
                actual += 1
                if index in wanted:
                    pictures[index] = Image.fromarray(frame.to_ndarray(format="rgb24"))
        return actual, list(indices), pictures

    actual, indices, pictures = sample(total)
    if not actual:
        raise ValueError("Empty video")
    if actual != total:
        total = actual
        actual, indices, pictures = sample(total)
        if actual != total:
            raise ValueError("Unstable frame count")
    frames = [pictures[i] for i in indices]
    return frames, dict(frame_timestamps=[i / source_fps for i in indices], source_fps=source_fps,
                        duration_seconds=total / source_fps, decoder="PyAV")


class VideoAudioPolicy:
    """media_loader.VideoAudioPolicy with the values EmbeddingInputProcessor passes (8192-token budget)."""

    def __init__(self, media_token_budget=8192, max_frame_pixels=512 * 32 * 32, min_frame_pixels=4 * 32 * 32,
                 max_seconds=MAX_AUDIO_SECONDS, max_frames=64):
        if not isinstance(max_frames, int) or max_frames < 2 or max_frames % 2:
            raise ValueError("AV max_frames must be an even integer >= 2")
        self.media_token_budget, self.max_frame_pixels = int(media_token_budget), int(max_frame_pixels)
        self.min_frame_pixels, self.max_seconds, self.max_frames = int(min_frame_pixels), float(max_seconds), max_frames

    def window(self, video_start, video_end, audio_start, audio_end):
        bounds = (video_start, video_end, audio_start, audio_end)
        if not all(math.isfinite(x) for x in bounds) or audio_end <= audio_start:
            raise ValueError("Invalid audiovisual time bounds")
        start = max(video_start, audio_start)
        if min(video_end, audio_end) - start <= 0:
            raise ValueError("No positive common audiovisual window")
        end = min(audio_end, start + self.max_seconds)
        video_end = min(video_end, end)
        duration = video_end - start
        fps = min(1.0, self.max_frames / duration)
        frames = min(self.max_frames, max(1, math.ceil(duration * fps - 1e-7)))
        return dict(start=start, end=end, video_end=video_end, fps=fps, frames=frames)

    def budget(self, frames, audio_samples):
        chunk = SAMPLE_RATE * CHUNK_SECONDS
        audio_tokens_ = int((audio_samples + chunk - 1) // chunk * TOKENS_PER_CHUNK)
        visual = self.media_token_budget - audio_tokens_
        groups = (frames + 1) // 2
        max_pixels = min(self.max_frame_pixels, visual * 32 * 32 // groups)
        if audio_samples <= 0 or max_pixels < self.min_frame_pixels:
            raise ValueError("AV media budget cannot hold this audio and video window")
        return dict(audio_tokens=audio_tokens_, visual_tokens=visual, max_pixels=max_pixels, total_pixels=visual * 32 * 32)


def _track_bounds(path, container, stream):
    av = _need("av")
    if stream.start_time is not None and stream.duration is not None and stream.duration > 0:
        s = float(stream.start_time * stream.time_base)
        return s, s + float(stream.duration * stream.time_base)
    tag = re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)", stream.metadata.get("DURATION", ""))
    if tag and stream.start_time is not None and "matroska" in container.format.name.split(","):
        s = float(stream.start_time * stream.time_base)
        h, minute, sec = tag.groups()
        e = 3600 * int(h) + 60 * int(minute) + float(sec)
        if e > s:
            return s, e
    first = last = last_end = None
    with av.open(path) as scan:
        for pkt in scan.demux(scan.streams[stream.index]):
            if pkt.pts is None or pkt.time_base is None:
                continue
            t = pkt.pts * pkt.time_base
            first = t if first is None else min(first, t)
            if last is None or t >= last:
                last = t
                last_end = t + pkt.duration * pkt.time_base if pkt.duration and pkt.duration > 0 else None
    if first is None or last_end is None or last_end <= first:
        raise ValueError(f"Missing verifiable {stream.type} time bounds")
    s = float(stream.start_time * stream.time_base) if stream.start_time is not None else float(first)
    if float(last_end) <= s:
        raise ValueError(f"Invalid {stream.type} end timestamp")
    return s, float(last_end)


def _frames_on_grid(path, start, end, fps, count, height, width, seek=False):
    """decode_worker.decode_video_frames_pyav: the frame nearest to each point of start + k/fps, scaled by FFmpeg."""
    av = _need("av")
    frames, pts = [], []
    grid = start + np.arange(count) / fps
    previous = None
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        if seek and start > 1.0:                    # windows of long files only; upstream decodes from the start
            container.seek(int((start - 1.0) / stream.time_base), stream=stream, backward=True)

        def append(frame, t):
            frames.append(frame.reformat(width=width, height=height, format="rgb24", interpolation="BICUBIC").to_ndarray())
            pts.append(t)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("Missing video PTS")
            t = float(frame.pts * frame.time_base)
            if previous is not None and t <= previous[0]:
                raise ValueError("Non-monotonic video PTS")
            if t >= end:
                break
            while len(frames) < count and grid[len(frames)] <= t:
                wanted = grid[len(frames)]
                chosen = (t, frame)
                if previous is not None and previous[0] >= start and (wanted - previous[0] < t - wanted):
                    chosen = previous
                append(chosen[1], chosen[0])
            previous = (t, frame)
            if len(frames) == count:
                break
        if previous is not None:
            while len(frames) < count and 0 <= grid[len(frames)] - previous[0] <= 1 / fps:
                append(previous[1], previous[0])
    if len(frames) != count or max(abs(np.asarray(pts) - grid)) > 1 / fps:
        raise ValueError("Decoded video does not cover the requested sampling grid")
    return frames, pts, grid


def _external_audio(path, max_seconds):
    av = _need("av")
    limit = math.ceil(max_seconds * SAMPLE_RATE)
    pieces, count, origin = [], 0, None
    with av.open(str(path)) as container:
        if len(container.streams.audio) != 1:
            raise ValueError("External audio requires exactly one audio track")
        stream = container.streams.audio[0]
        stream.codec_context.thread_count = 1
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)

        def consume(frame):
            nonlocal count, origin
            if count >= limit:
                return
            if frame.pts is None:
                raise ValueError("Missing external audio PTS")
            t = float(frame.pts * frame.time_base)
            if origin is None:
                origin = t
            if abs(t - origin - count / SAMPLE_RATE) > 0.002:
                raise ValueError("External audio PTS discontinuity")
            values = frame.to_ndarray().reshape(-1)[:limit - count]
            pieces.append(values.copy())
            count += len(values)
        for frame in container.decode(stream):
            for output in resampler.resample(frame):
                consume(output)
            if count >= limit:
                break
        for output in resampler.resample(None):
            consume(output)
    if not count:
        raise ValueError("Empty external audio")
    return np.concatenate(pieces)


def decode_av(path, audio_path=None, max_frames: int = 64, max_seconds: float = MAX_AUDIO_SECONDS,
              start: float | None = None, end: float | None = None) -> dict:
    """A video with its own soundtrack (or ``audio_path`` aligned to the video's first frame), decoded as upstream's
    ``ReadVideoAudio`` does. Returns {frames: list of HxWx3 uint8, audio: float32 16 kHz mono, fps, start_seconds,
    frame_timestamps (relative to start), min_pixels, max_pixels, total_pixels, detail}.

    ``start``/``end`` (seconds on the file's timeline) cut a window out of a longer file; this is an extension, the
    policy inside the window is upstream's."""
    av = _need("av")
    path = str(path)
    policy = VideoAudioPolicy(max_seconds=max_seconds, max_frames=max_frames)
    if zipfile.is_zipfile(path):
        raise ValueError("frame ZIP archives are not supported by this port; pass the frames as images")
    if audio_path is not None:
        wave = _external_audio(audio_path, max_seconds)
        with av.open(path) as container:
            if len(container.streams.video) != 1:
                raise ValueError("Joint AV requires exactly one video track")
            stream = container.streams.video[0]
            v0, v1 = _track_bounds(path, container, stream)
            oh, ow = stream.height, stream.width
        plan = policy.window(0, v1 - v0, 0, len(wave) / SAMPLE_RATE)
        wave = wave[:math.ceil(plan["end"] * SAMPLE_RATE - 1e-6)].copy()
        budget = policy.budget(plan["frames"], len(wave))
        h, w = smart_resize(oh, ow, factor=32, min_pixels=policy.min_frame_pixels, max_pixels=budget["max_pixels"])
        frames, pts, _ = _frames_on_grid(path, v0, v0 + plan["video_end"], plan["fps"], plan["frames"], h, w)
        pts = [p - v0 for p in pts]
        start_s = plan["start"]
    else:
        with av.open(path) as container:
            if len(container.streams.video) != 1 or len(container.streams.audio) != 1:
                raise ValueError("Joint AV input requires one video track and one audio track")
            video, audio = container.streams.video[0], container.streams.audio[0]
            v0, v1 = _track_bounds(path, container, video)
            a0, a1 = _track_bounds(path, container, audio)
            if start is not None:
                v0, a0 = max(v0, float(start)), max(a0, float(start))
            if end is not None:
                v1, a1 = min(v1, float(end)), min(a1, float(end))
            plan = policy.window(v0, v1, a0, a1)
            oh, ow = video.height, video.width
        s, e, fps, count = plan["start"], plan["end"], plan["fps"], plan["frames"]
        pieces, cursor, tol = [], None, 0.002
        with av.open(path) as container:
            stream = container.streams.audio[0]
            stream.codec_context.thread_count = 1
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)

            def consume(frame):
                nonlocal cursor
                if frame.pts is None:
                    raise ValueError("Missing decoded audio PTS")
                t = float(frame.pts * frame.time_base)
                values = frame.to_ndarray().reshape(-1)
                lo = max(0, math.ceil((s - t) * SAMPLE_RATE - 1e-06))
                hi = min(len(values), math.ceil((e - t) * SAMPLE_RATE - 1e-06))
                if hi <= lo:
                    return
                actual = t + lo / SAMPLE_RATE
                expected = s if cursor is None else cursor
                if abs(actual - expected) > tol:
                    raise ValueError(f"Audio PTS discontinuity: actual={actual}, expected={expected}")
                pieces.append(values[lo:hi].copy())
                cursor = actual + (hi - lo) / SAMPLE_RATE
            if start is not None and start > 0:
                container.seek(int(max(0.0, s - 1.0) / stream.time_base), stream=stream, backward=True)
            for frame in container.decode(stream):
                if frame.pts is None:
                    raise ValueError("Missing source audio PTS")
                if float(frame.pts * frame.time_base) >= e + 0.1:
                    break
                for output in resampler.resample(frame):
                    consume(output)
            for output in resampler.resample(None):
                consume(output)
        if not pieces or abs(cursor - e) > tol:
            raise ValueError("Decoded audio does not cover the requested common window")
        wave = np.concatenate(pieces)
        if abs(len(wave) / SAMPLE_RATE - (e - s)) > tol:
            raise ValueError("Cumulative audio timing drift")
        budget = policy.budget(count, len(wave))
        h, w = smart_resize(oh, ow, factor=32, min_pixels=policy.min_frame_pixels, max_pixels=budget["max_pixels"])
        frames, pts, _ = _frames_on_grid(path, s, plan.get("video_end", e), fps, count, h, w,
                                          seek=start is not None)
        start_s = s
    return dict(frames=frames, audio=wave.astype(np.float32), fps=plan["fps"], start_seconds=start_s,
                frame_timestamps=[float(t) - start_s for t in pts], min_pixels=policy.min_frame_pixels,
                max_pixels=budget["max_pixels"], total_pixels=budget["total_pixels"],
                detail=dict(plan, **budget, frame_hw=[h, w], audio_samples=len(wave)))


def has_audio(path) -> bool:
    try:
        av = _need("av")
        with av.open(str(path)) as c:
            return bool(c.streams.audio)
    except Exception:  # noqa: BLE001
        return False


def media_kind(path) -> str | None:
    ext = Path(str(path)).suffix.lower()
    if ext in AUDIO_EXT:
        return "audio"
    return None
