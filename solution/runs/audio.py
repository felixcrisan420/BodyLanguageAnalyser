"""Decode the recording's audio on the same presentation clock as the video."""

from dataclasses import dataclass
from fractions import Fraction

import av
import numpy as np


SAMPLE_RATE = 16_000
SAMPLES_PER_MS = SAMPLE_RATE // 1000


@dataclass
class AudioSpan:
    start: int  # absolute position in the recording's 16 kHz sample clock
    samples: np.ndarray

    @property
    def end(self):
        return self.start + self.samples.size


def read_audio(recording):
    """Return contiguous mono spans, preserving audio offsets and dropouts."""
    spans = []
    with av.open(str(recording)) as container:
        if not container.streams.audio:
            raise ValueError(f"No audio track in {recording}.")
        track = container.streams.audio[0]
        resampler = None
        chunks = []
        start = None
        expected = None
        source_rate = None

        def collect(frames):
            chunks.extend(frame.to_ndarray().ravel() for frame in frames)

        def finish_span():
            if resampler is None:
                return
            collect(resampler.resample(None))
            if chunks:
                samples = np.concatenate(chunks)
                # openSMILE converts normalized floats to int16 internally.
                np.clip(samples, -1.0, 32767 / 32768, out=samples)
                if spans and start < spans[-1].end:
                    raise ValueError(f"Audio timestamps overlap in {recording}.")
                spans.append(AudioSpan(start, samples))
                chunks.clear()

        for frame in container.decode(track):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"Audio frame is missing its presentation timestamp in {recording}.")
            timestamp = frame.pts * frame.time_base
            # half an audio frame: real recordings (e.g. the Windows Camera app) jitter by a few samples
            tick = max(frame.time_base, Fraction(frame.samples, 2 * frame.sample_rate))
            if expected is None or abs(timestamp - expected) > tick or frame.sample_rate != source_rate:
                finish_span()
                start = round(timestamp * SAMPLE_RATE)
                expected = timestamp
                source_rate = frame.sample_rate
                resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)

            expected += Fraction(frame.samples, frame.sample_rate)
            # Absolute timing is handled above, independently of resampler buffering.
            frame.pts = None
            collect(resampler.resample(frame))

        finish_span()

    if not spans:
        raise ValueError(f"No decodable audio samples in {recording}.")
    return spans


def find_pauses(spans, threshold_dbfs, min_pause_ms):
    """Find sustained low-level audio in 10 ms blocks within each span."""
    block = SAMPLE_RATE // 100
    minimum = min_pause_ms * SAMPLES_PER_MS
    threshold_power = 10 ** (threshold_dbfs / 10)
    pauses = []
    for span in spans:
        starts = np.arange(0, span.samples.size, block)
        lengths = np.minimum(block, span.samples.size - starts)
        power = np.add.reduceat(np.square(span.samples), starts) / lengths
        quiet = power <= threshold_power

        changes = np.flatnonzero(np.diff(quiet, prepend=False, append=False))
        for first, last in changes.reshape(-1, 2):
            start = span.start + first * int(block)
            end = min(span.start + last * int(block), span.end)
            if end - start >= minimum:
                pauses.append((start, end))
    return pauses
