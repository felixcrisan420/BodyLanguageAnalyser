"""Extract openSMILE voice features and summarize them on the team window grid."""

from dataclasses import dataclass

import numpy as np
import opensmile

import project

if __package__:
    from .audio import SAMPLE_RATE, SAMPLES_PER_MS
else:
    from audio import SAMPLE_RATE, SAMPLES_PER_MS


WINDOW_MS = project.WINDOW_MS  # the same for every channel, set in project.py
WINDOW_SAMPLES = WINDOW_MS * SAMPLES_PER_MS
MIN_FUNCTIONAL_SAMPLES = SAMPLE_RATE // 10
PITCH = "F0semitoneFrom27.5Hz_sma3nz"
LOUDNESS = "Loudness_sma3"
PERIODIC_PREFIXES = ("F0semitone", "jitterLocal", "shimmerLocal", "HNRdBACF",
                     "logRelF0", "F1", "F2", "F3")
FRAME_SIGNALS = ["voice_voiced", "voice_pitch_hz", "voice_loudness"]
WINDOW_SIGNALS = [
    "voice_audio_coverage", "voice_pause_fraction", "voice_voiced_fraction",
    "voice_pitch_hz_mean", "voice_loudness_mean",
    "voice_pitch_delta_semitones", "voice_loudness_delta",
    "voice_functionals_valid",
]


@dataclass
class VoiceFrames:
    start: np.ndarray
    end: np.ndarray
    values: np.ndarray


def pitch_hz(semitones):
    return 27.5 * 2 ** (semitones / 12)


def finite_mean(values):
    valid = values[np.isfinite(values)]
    return float(valid.mean()) if valid.size else None


def finite_median(values):
    valid = values[np.isfinite(values)]
    return float(np.median(valid)) if valid.size else None


class VoiceAnalyzer:
    def __init__(self):
        feature_set = opensmile.FeatureSet.eGeMAPSv02
        self.descriptors = opensmile.Smile(
            feature_set=feature_set, feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
        )
        self.functionals = opensmile.Smile(
            feature_set=feature_set, feature_level=opensmile.FeatureLevel.Functionals,
        )
        self.feature_names = list(self.descriptors.feature_names)
        self.functional_names = list(self.functionals.feature_names)
        self.pitch_index = self.feature_names.index(PITCH)
        self.loudness_index = self.feature_names.index(LOUDNESS)

    def frames(self, spans):
        starts, ends, values = [], [], []
        for span in spans:
            if span.samples.size < MIN_FUNCTIONAL_SAMPLES:
                continue
            frame = self.descriptors.process_signal(span.samples, SAMPLE_RATE)
            start = frame.index.get_level_values("start").total_seconds().to_numpy()
            end = frame.index.get_level_values("end").total_seconds().to_numpy()
            starts.append(np.rint(start * SAMPLE_RATE).astype(int) + span.start)
            ends.append(np.minimum(np.rint(end * SAMPLE_RATE).astype(int) + span.start, span.end))
            values.append(frame[self.feature_names].to_numpy(dtype=float))

        if not starts:
            empty = np.array([], dtype=int)
            return VoiceFrames(empty, empty, np.empty((0, len(self.feature_names))))
        return VoiceFrames(np.concatenate(starts), np.concatenate(ends), np.concatenate(values))

    def baseline(self, frames):
        pitch = frames.values[:, self.pitch_index]
        loudness = frames.values[:, self.loudness_index]
        voiced = np.isfinite(pitch) & (pitch > 0) & np.isfinite(loudness)
        if not np.any(voiced):
            raise ValueError("The baseline recording has no usable voiced frames.")
        return float(np.median(pitch[voiced])), float(np.median(loudness[voiced]))

    def frame_rows(self, frames):
        for start, end, values in zip(frames.start, frames.end, frames.values, strict=True):
            pitch, loudness = values[self.pitch_index], values[self.loudness_index]
            voiced = bool(pitch > 0) if np.isfinite(pitch) else None
            descriptors = (
                float(value) if np.isfinite(value) and (voiced or not name.startswith(PERIODIC_PREFIXES))
                else None
                for name, value in zip(self.feature_names, values, strict=True)
            )
            yield [
                start / SAMPLES_PER_MS, end / SAMPLES_PER_MS,
                int(voiced) if voiced is not None else None,
                float(pitch_hz(pitch)) if voiced else None,
                float(loudness) if np.isfinite(loudness) else None,
                *descriptors,
            ]

    def window_functionals(self, samples, voiced):
        if samples is None or samples.size < MIN_FUNCTIONAL_SAMPLES:
            return False, [None] * len(self.functional_names)
        frame = self.functionals.process_signal(samples, SAMPLE_RATE)
        values = frame[self.functional_names].iloc[0].to_numpy(dtype=float)
        return bool(np.isfinite(values).any()), [
            float(value) if np.isfinite(value) and (voiced or not name.startswith(PERIODIC_PREFIXES))
            else None
            for name, value in zip(self.functional_names, values, strict=True)
        ]

    def window_rows(self, spans, frames, pauses, baseline=None):
        first = (spans[0].start // WINDOW_SAMPLES) * WINDOW_SAMPLES
        pitch = frames.values[:, self.pitch_index]
        loudness = frames.values[:, self.loudness_index]
        span_index = pause_index = 0

        for start in range(first, spans[-1].end, WINDOW_SAMPLES):
            end = start + WINDOW_SAMPLES
            while span_index < len(spans) and spans[span_index].end <= start:
                span_index += 1
            segments = []
            for index in range(span_index, len(spans)):
                span = spans[index]
                if span.start >= end:
                    break
                segments.append(span.samples[max(start - span.start, 0):end - span.start])
            covered = sum(segment.size for segment in segments)

            while pause_index < len(pauses) and pauses[pause_index][1] <= start:
                pause_index += 1
            paused = 0
            for index in range(pause_index, len(pauses)):
                pause_start, pause_end = pauses[index]
                if pause_start >= end:
                    break
                paused += min(end, pause_end) - max(start, pause_start)

            left, right = np.searchsorted(frames.start, [start, end])
            window_pitch = pitch[left:right]
            window_loudness = loudness[left:right]
            observed = np.isfinite(window_pitch)
            voiced = observed & (window_pitch > 0)
            voiced_pitch = window_pitch[voiced]
            voiced_loudness = finite_median(window_loudness[voiced])  # median, like the baseline
            samples = segments[0] if len(segments) == 1 else None
            valid, functionals = self.window_functionals(samples, voiced.any())
            yield [
                start // SAMPLES_PER_MS, end // SAMPLES_PER_MS,
                covered / WINDOW_SAMPLES, paused / covered if covered else None,
                float(voiced.sum() / observed.sum()) if observed.any() else None,
                finite_mean(pitch_hz(voiced_pitch)), finite_mean(window_loudness),
                float(np.median(voiced_pitch) - baseline[0]) if baseline and voiced.any() else None,
                voiced_loudness - baseline[1] if baseline and voiced_loudness is not None else None,
                int(valid), *functionals,
            ]
