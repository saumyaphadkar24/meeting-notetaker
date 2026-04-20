from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy.spatial.distance import cosine


@dataclass
class SpeakerProfile:
    centroid: np.ndarray  # mean MFCC vector, shape (13,)
    sample_count: int


class SpeakerTracker:
    def __init__(self, diversity_threshold: float) -> None:
        self._threshold = diversity_threshold
        self._profiles: list[SpeakerProfile] = []

    def add_segment(self, audio: np.ndarray, sr: int) -> None:
        if audio.size < sr * 0.5:
            return
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        vector = np.mean(mfcc, axis=1)

        if not self._profiles:
            self._profiles.append(SpeakerProfile(centroid=vector, sample_count=1))
            return

        distances = [cosine(vector, p.centroid) for p in self._profiles]
        closest = int(np.argmin(distances))

        if distances[closest] > self._threshold:
            self._profiles.append(SpeakerProfile(centroid=vector, sample_count=1))
        else:
            p = self._profiles[closest]
            updated_centroid = (p.centroid * p.sample_count + vector) / (p.sample_count + 1)
            self._profiles[closest] = SpeakerProfile(centroid=updated_centroid, sample_count=p.sample_count + 1)

    def speaker_count(self) -> int:
        return len(self._profiles)

    def reset(self) -> None:
        self._profiles.clear()
