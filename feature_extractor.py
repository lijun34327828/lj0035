import librosa
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import json
import warnings

warnings.filterwarnings("ignore")


@dataclass
class RhythmFeatures:
    tempo: float
    rhythm_energy: float
    beat_strength: float
    pulse_clarity: float


@dataclass
class MelodyFeatures:
    melody_centroid: float
    melody_variance: float
    pitch_range: float
    key_signature: str
    mode: str


@dataclass
class InstrumentFeatures:
    instrument_weights: Dict[str, float] = field(default_factory=dict)
    dominant_instruments: List[str] = field(default_factory=list)


@dataclass
class ClassificationResult:
    genre_tags: List[Tuple[str, float]]
    era_tag: str
    emotion_tags: List[Tuple[str, float]]


@dataclass
class AudioFeatureSet:
    rhythm: RhythmFeatures
    melody: MelodyFeatures
    instruments: InstrumentFeatures
    classification: ClassificationResult
    mfcc_mean: List[float]
    chroma_mean: List[float]
    spectral_centroid: float
    spectral_bandwidth: float
    spectral_rolloff: float
    zero_crossing_rate: float
    rms_energy: float
    feature_vector: List[float]


GENRE_RULES = {
    "流行": {"tempo_range": (80, 130), "spectral_bw_high": 2500, "zcr_low": 0.1, "chroma_complexity": (0.3, 0.7)},
    "摇滚": {"tempo_range": (100, 180), "spectral_rolloff_high": 6000, "energy_high": 0.4, "distortion_hint": True},
    "电子": {"tempo_range": (110, 150), "rhythm_regularity": 0.8, "spectral_brightness": 0.6, "beat_strength": 0.7},
    "古典": {"tempo_range": (60, 120), "spectral_centroid_low": 1500, "chroma_complexity": (0.5, 0.9), "zcr_low": 0.08},
    "爵士": {"tempo_range": (80, 140), "chroma_variance": 0.4, "spectral_rolloff_mid": (3000, 6000), "swing_hint": True},
    "民谣": {"tempo_range": (70, 110), "spectral_centroid_mid": (1000, 2500), "zcr_mid": (0.05, 0.15), "energy_low": 0.3},
    "嘻哈": {"tempo_range": (80, 120), "rms_lowfreq_dominant": 0.7, "beat_strength": 0.8, "zcr_low": 0.1},
    "R&B": {"tempo_range": (70, 100), "spectral_smoothness": 0.6, "chroma_harmony": 0.7},
    "乡村": {"tempo_range": (80, 120), "spectral_centroid_mid": (1500, 3000), "energy_mid": (0.2, 0.4)},
    "金属": {"tempo_range": (100, 200), "spectral_rolloff_high": 7000, "distortion_hint": True, "energy_high": 0.5},
}

ERA_RULES = {
    "1960s": {"tempo_range": (80, 130), "spectral_rolloff_low": 4000, "warm_tone": True},
    "1970s": {"tempo_range": (90, 140), "spectral_rolloff_mid": (3500, 5500), "groove_hint": True},
    "1980s": {"tempo_range": (100, 150), "bright_synth": True, "electronic_hint": 0.5},
    "1990s": {"tempo_range": (90, 150), "grunge_hint": True, "hiphop_rise": True},
    "2000s": {"tempo_range": (90, 140), "pop_polish": True, "rnb_influence": 0.4},
    "2010s": {"tempo_range": (100, 160), "electronic_dominant": 0.6, "trap_hint": True},
    "2020s": {"tempo_range": (100, 170), "hyperpop_bright": True, "genre_blend": 0.7},
}

EMOTION_RULES = {
    "欢快": {"tempo_high": 110, "mode_major": True, "energy_high": 0.35, "brightness_high": 0.5},
    "悲伤": {"tempo_low": 90, "mode_minor": True, "energy_low": 0.25, "brightness_low": 0.35},
    "激昂": {"tempo_high": 120, "energy_high": 0.5, "intensity_high": 0.6},
    "平静": {"tempo_mid": (60, 100), "energy_low": 0.2, "smoothness_high": 0.6},
    "忧郁": {"mode_minor": True, "spectral_dark": True, "tempo_mid": (70, 100)},
    "浪漫": {"mode_major": True, "tempo_mid": (70, 100), "warm_smooth": 0.7},
    "紧张": {"tempo_high": 130, "chroma_dissonance": 0.5, "intensity_high": 0.5},
    "放松": {"tempo_mid": (60, 90), "smoothness_high": 0.7, "energy_mid": (0.1, 0.3)},
}

INSTRUMENT_PROFILES = {
    "钢琴": {"spectral_centroid_mid": (1500, 3500), "attack_mid": True, "harmonic_rich": 0.7},
    "吉他": {"spectral_centroid_mid": (800, 2500), "pluck_attack": True, "string_timbre": 0.6},
    "鼓": {"rhythm_strength": 0.7, "low_freq_dominant": 0.5, "transient_rich": 0.8},
    "贝斯": {"low_freq_dominant": 0.7, "rhythm_anchor": 0.6, "spectral_centroid_low": 500},
    "小提琴": {"spectral_centroid_high": 3000, "bowed_timbre": 0.7, "high_freq_presence": 0.6},
    "人声": {"formant_presence": True, "spectral_centroid_mid": (1000, 3000), "microtonal": 0.5},
    "合成器": {"spectral_bright": 0.7, "electronic_timbre": 0.8, "modulation_rich": 0.6},
    "管乐器": {"breath_timbre": 0.6, "spectral_centroid_mid": (1500, 3500), "sustained_tone": 0.7},
}


class FeatureExtractor:
    def __init__(self, sr: int = 22050):
        self.sr = sr
        self.n_mfcc = 20
        self.n_chroma = 12

    def extract_rhythm(self, y: np.ndarray, sr: int) -> RhythmFeatures:
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)

        if isinstance(tempo, np.ndarray):
            tempo = float(np.mean(tempo))

        tempo = float(tempo)

        if len(beat_frames) > 1:
            beat_times = librosa.frames_to_time(beat_frames, sr=sr)
            beat_intervals = np.diff(beat_times)
            if len(beat_intervals) > 0:
                rhythm_energy = float(1.0 - (np.std(beat_intervals) / (np.mean(beat_intervals) + 1e-6)))
                rhythm_energy = max(0.0, min(1.0, rhythm_energy))
            else:
                rhythm_energy = 0.5
        else:
            rhythm_energy = 0.3

        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        pulse_clarity = float(np.mean(onset_env) / (np.max(onset_env) + 1e-6))
        pulse_clarity = max(0.0, min(1.0, pulse_clarity))

        beat_strength = float(np.mean(librosa.feature.rms(y=y)[0]))
        beat_strength = max(0.0, min(1.0, beat_strength * 5))

        return RhythmFeatures(
            tempo=tempo,
            rhythm_energy=rhythm_energy,
            beat_strength=beat_strength,
            pulse_clarity=pulse_clarity
        )

    def extract_melody(self, y: np.ndarray, sr: int) -> MelodyFeatures:
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)

        pitch_chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        melody_centroid = float(np.sum(np.arange(12) * np.mean(pitch_chroma, axis=1)) / (np.sum(np.mean(pitch_chroma, axis=1)) + 1e-6))
        melody_variance = float(np.std(chroma_mean))

        chroma_flat = chroma.flatten()
        pitch_range = float(np.std(np.where(chroma_flat > 0.1 * np.max(chroma_flat))[0]) / 10.0) if np.sum(chroma_flat > 0.1 * np.max(chroma_flat)) > 10 else 0.5

        key_idx = int(np.argmax(chroma_mean))
        note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        key_signature = note_names[key_idx]

        major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
        minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

        major_scores = [np.corrcoef(np.roll(chroma_mean, -i), major_profile)[0, 1] for i in range(12)]
        minor_scores = [np.corrcoef(np.roll(chroma_mean, -i), minor_profile)[0, 1] for i in range(12)]

        max_major = max(major_scores)
        max_minor = max(minor_scores)

        mode = "大调" if max_major > max_minor else "小调"

        return MelodyFeatures(
            melody_centroid=melody_centroid,
            melody_variance=melody_variance,
            pitch_range=pitch_range,
            key_signature=key_signature,
            mode=mode
        )

    def extract_instruments(self, y: np.ndarray, sr: int) -> InstrumentFeatures:
        spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))
        spectral_bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]))
        zero_crossing = float(np.mean(librosa.feature.zero_crossing_rate(y=y)[0]))
        rms = float(np.mean(librosa.feature.rms(y=y)[0]))
        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc), axis=1)

        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        transient_rich = float(np.std(onset_env) / (np.mean(onset_env) + 1e-6))
        transient_rich = max(0.0, min(1.0, transient_rich))

        harmonic, percussive = librosa.effects.hpss(y)
        harmonic_ratio = float(np.sum(harmonic ** 2) / (np.sum(y ** 2) + 1e-6))
        percussive_ratio = float(np.sum(percussive ** 2) / (np.sum(y ** 2) + 1e-6))

        instrument_scores: Dict[str, float] = defaultdict(float)

        sc_norm = min(1.0, spectral_centroid / 4000.0)
        bw_norm = min(1.0, spectral_bandwidth / 3000.0)
        mfcc_energy = float(np.mean(np.abs(mfcc[1:5]))) / 100.0

        instrument_scores["钢琴"] = (
            (1.0 if 1500 < spectral_centroid < 3500 else max(0.0, 1.0 - abs(spectral_centroid - 2500) / 2000.0)) * 0.35 +
            harmonic_ratio * 0.35 +
            max(0.0, 1.0 - transient_rich) * 0.3
        )

        instrument_scores["吉他"] = (
            (1.0 if 800 < spectral_centroid < 2500 else max(0.0, 1.0 - abs(spectral_centroid - 1500) / 1500.0)) * 0.3 +
            harmonic_ratio * 0.3 +
            transient_rich * 0.2 +
            percussive_ratio * 0.2
        )

        instrument_scores["鼓"] = (
            percussive_ratio * 0.4 +
            transient_rich * 0.3 +
            (1.0 if spectral_centroid < 1500 else max(0.0, 1.0 - (spectral_centroid - 1500) / 3000.0)) * 0.3
        )

        instrument_scores["贝斯"] = (
            (1.0 if spectral_centroid < 500 else max(0.0, 1.0 - (spectral_centroid - 500) / 2000.0)) * 0.4 +
            percussive_ratio * 0.3 +
            (1.0 - zero_crossing * 3) * 0.3
        )

        instrument_scores["小提琴"] = (
            (1.0 if spectral_centroid > 3000 else sc_norm) * 0.3 +
            harmonic_ratio * 0.4 +
            (1.0 - transient_rich) * 0.3
        )

        instrument_scores["人声"] = (
            (1.0 if 1000 < spectral_centroid < 3000 else max(0.0, 1.0 - abs(spectral_centroid - 2000) / 2000.0)) * 0.25 +
            harmonic_ratio * 0.25 +
            mfcc_energy * 0.3 +
            bw_norm * 0.2
        )

        instrument_scores["合成器"] = (
            sc_norm * 0.3 +
            bw_norm * 0.2 +
            zero_crossing * 3 * 0.25 +
            transient_rich * 0.25
        )

        instrument_scores["管乐器"] = (
            harmonic_ratio * 0.4 +
            (1.0 if 1500 < spectral_centroid < 3500 else max(0.0, 1.0 - abs(spectral_centroid - 2500) / 2000.0)) * 0.3 +
            (1.0 - transient_rich) * 0.3
        )

        for k in instrument_scores:
            instrument_scores[k] = round(max(0.0, min(1.0, instrument_scores[k])), 3)

        sorted_instruments = sorted(instrument_scores.items(), key=lambda x: x[1], reverse=True)
        total_score = sum(v for _, v in sorted_instruments) + 1e-6
        instrument_weights = {k: round(v / total_score, 3) for k, v in sorted_instruments}

        dominant = [k for k, v in sorted_instruments if v > 0.15][:4]
        if not dominant:
            dominant = [sorted_instruments[0][0]] if sorted_instruments else []

        return InstrumentFeatures(
            instrument_weights=instrument_weights,
            dominant_instruments=dominant
        )

    def classify_genre(self, rhythm: RhythmFeatures, melody: MelodyFeatures,
                       instruments: InstrumentFeatures, y: np.ndarray, sr: int) -> List[Tuple[str, float]]:
        tempo = rhythm.tempo
        beat_strength = rhythm.beat_strength
        rhythm_energy = rhythm.rhythm_energy

        spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))
        spectral_bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]))
        spectral_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)[0]))
        rms = float(np.mean(librosa.feature.rms(y=y)[0]))

        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_complexity = float(np.std(chroma) / (np.mean(chroma) + 1e-6))
        chroma_complexity = min(1.0, chroma_complexity)

        distortion_hint = instruments.instrument_weights.get("吉他", 0) > 0.15 and rms > 0.15
        brightness = min(1.0, spectral_centroid / 4000.0)
        energy = min(1.0, rms * 5)

        genre_scores: Dict[str, float] = {}

        for genre, rules in GENRE_RULES.items():
            score = 0.0
            weight_sum = 0.0

            if "tempo_range" in rules:
                t_min, t_max = rules["tempo_range"]
                tempo_score = 1.0 - min(1.0, abs(max(t_min, min(t_max, tempo)) - tempo) / 50.0)
                score += tempo_score * 0.2
                weight_sum += 0.2

            if "spectral_bw_high" in rules:
                sc = 1.0 if spectral_bandwidth < rules["spectral_bw_high"] else max(0.0, 1.0 - (spectral_bandwidth - rules["spectral_bw_high"]) / 1000.0)
                score += sc * 0.1
                weight_sum += 0.1

            if "spectral_rolloff_high" in rules:
                sc = 1.0 if spectral_rolloff > rules["spectral_rolloff_high"] else max(0.0, spectral_rolloff / rules["spectral_rolloff_high"])
                score += sc * 0.15
                weight_sum += 0.15

            if "spectral_rolloff_low" in rules:
                sc = 1.0 if spectral_rolloff < rules["spectral_rolloff_low"] else max(0.0, 1.0 - (spectral_rolloff - rules["spectral_rolloff_low"]) / 3000.0)
                score += sc * 0.1
                weight_sum += 0.1

            if "spectral_rolloff_mid" in rules:
                lo, hi = rules["spectral_rolloff_mid"]
                mid = (lo + hi) / 2
                sc = 1.0 - min(1.0, abs(max(lo, min(hi, spectral_rolloff)) - spectral_rolloff) / 3000.0)
                score += sc * 0.1
                weight_sum += 0.1

            if "spectral_centroid_low" in rules:
                sc = 1.0 if spectral_centroid < rules["spectral_centroid_low"] else max(0.0, 1.0 - (spectral_centroid - rules["spectral_centroid_low"]) / 3000.0)
                score += sc * 0.1
                weight_sum += 0.1

            if "spectral_centroid_mid" in rules:
                lo, hi = rules["spectral_centroid_mid"]
                sc = 1.0 - min(1.0, abs(max(lo, min(hi, spectral_centroid)) - spectral_centroid) / 2000.0)
                score += sc * 0.1
                weight_sum += 0.1

            if "spectral_centroid_high" in rules:
                pass

            if "zcr_low" in rules:
                sc = 1.0 if zcr < rules["zcr_low"] else max(0.0, 1.0 - (zcr - rules["zcr_low"]) * 10)
                score += sc * 0.1
                weight_sum += 0.1

            if "zcr_mid" in rules:
                lo, hi = rules["zcr_mid"]
                sc = 1.0 - min(1.0, abs(max(lo, min(hi, zcr)) - zcr) * 20)
                score += sc * 0.05
                weight_sum += 0.05

            if "energy_high" in rules:
                sc = 1.0 if energy > rules["energy_high"] else max(0.0, energy / rules["energy_high"])
                score += sc * 0.1
                weight_sum += 0.1

            if "energy_low" in rules:
                sc = 1.0 if energy < rules["energy_low"] else max(0.0, 1.0 - (energy - rules["energy_low"]) / 0.5)
                score += sc * 0.1
                weight_sum += 0.1

            if "energy_mid" in rules:
                lo, hi = rules["energy_mid"]
                sc = 1.0 - min(1.0, abs(max(lo, min(hi, energy)) - energy) / 0.5)
                score += sc * 0.1
                weight_sum += 0.1

            if "chroma_complexity" in rules:
                lo, hi = rules["chroma_complexity"]
                sc = 1.0 - min(1.0, abs(max(lo, min(hi, chroma_complexity)) - chroma_complexity) * 3)
                score += sc * 0.1
                weight_sum += 0.1

            if "rhythm_regularity" in rules:
                sc = rhythm_energy if rhythm_energy > rules["rhythm_regularity"] else rhythm_energy / rules["rhythm_regularity"]
                score += sc * 0.1
                weight_sum += 0.1

            if "spectral_brightness" in rules:
                sc = 1.0 if brightness > rules["spectral_brightness"] else brightness / rules["spectral_brightness"]
                score += sc * 0.1
                weight_sum += 0.1

            if "beat_strength" in rules:
                sc = 1.0 if beat_strength > rules["beat_strength"] else beat_strength / rules["beat_strength"]
                score += sc * 0.1
                weight_sum += 0.1

            if "distortion_hint" in rules and rules["distortion_hint"]:
                sc = 1.0 if distortion_hint else 0.4
                score += sc * 0.1
                weight_sum += 0.1

            if "swing_hint" in rules:
                sc = 0.5 + 0.5 * instruments.instrument_weights.get("钢琴", 0)
                score += sc * 0.05
                weight_sum += 0.05

            if "rms_lowfreq_dominant" in rules:
                sc = 1.0 if (instruments.instrument_weights.get("贝斯", 0) + instruments.instrument_weights.get("鼓", 0)) > rules["rms_lowfreq_dominant"] else 0.5
                score += sc * 0.1
                weight_sum += 0.1

            if "spectral_smoothness" in rules:
                sc = 1.0 - min(1.0, chroma_complexity * 1.5)
                sc = max(0.0, sc)
                score += sc * 0.1
                weight_sum += 0.1

            if "chroma_harmony" in rules:
                sc = 0.5 + 0.5 * chroma_complexity
                score += sc * 0.05
                weight_sum += 0.05

            genre_scores[genre] = score / weight_sum if weight_sum > 0 else 0.0

        sorted_genres = sorted(genre_scores.items(), key=lambda x: x[1], reverse=True)
        return [(g, round(s, 3)) for g, s in sorted_genres[:5] if s > 0.3] or [(sorted_genres[0][0], round(sorted_genres[0][1], 3))]

    def classify_era(self, rhythm: RhythmFeatures, instruments: InstrumentFeatures,
                     y: np.ndarray, sr: int) -> str:
        tempo = rhythm.tempo
        spectral_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]))
        spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))
        brightness = min(1.0, spectral_centroid / 4000.0)
        electronic_hint = instruments.instrument_weights.get("合成器", 0)
        guitar_hint = instruments.instrument_weights.get("吉他", 0)

        era_scores: Dict[str, float] = {}

        for era, rules in ERA_RULES.items():
            score = 0.0
            w = 0.0

            if "tempo_range" in rules:
                t_min, t_max = rules["tempo_range"]
                s = 1.0 - min(1.0, abs(max(t_min, min(t_max, tempo)) - tempo) / 50.0)
                score += s * 0.2
                w += 0.2

            if "spectral_rolloff_low" in rules:
                s = 1.0 if spectral_rolloff < rules["spectral_rolloff_low"] else max(0.0, 1.0 - (spectral_rolloff - rules["spectral_rolloff_low"]) / 4000.0)
                score += s * 0.2
                w += 0.2

            if "spectral_rolloff_mid" in rules:
                lo, hi = rules["spectral_rolloff_mid"]
                mid = (lo + hi) / 2
                s = 1.0 - min(1.0, abs(max(lo, min(hi, spectral_rolloff)) - spectral_rolloff) / 3000.0)
                score += s * 0.2
                w += 0.2

            if "warm_tone" in rules:
                s = 1.0 - brightness
                score += s * 0.15
                w += 0.15

            if "bright_synth" in rules:
                s = (brightness + electronic_hint) / 2
                score += s * 0.2
                w += 0.2

            if "electronic_hint" in rules:
                s = electronic_hint if electronic_hint > rules["electronic_hint"] else electronic_hint / max(0.1, rules["electronic_hint"])
                score += s * 0.15
                w += 0.15

            if "grunge_hint" in rules:
                s = guitar_hint
                score += s * 0.1
                w += 0.1

            if "hiphop_rise" in rules:
                s = instruments.instrument_weights.get("鼓", 0) + instruments.instrument_weights.get("贝斯", 0)
                score += min(1.0, s) * 0.1
                w += 0.1

            if "pop_polish" in rules:
                s = 1.0 - abs(spectral_centroid - 2000) / 3000.0
                score += max(0.0, s) * 0.1
                w += 0.1

            if "rnb_influence" in rules:
                s = instruments.instrument_weights.get("人声", 0)
                score += s * 0.1
                w += 0.1

            if "electronic_dominant" in rules:
                s = electronic_hint if electronic_hint > rules["electronic_dominant"] else electronic_hint / max(0.1, rules["electronic_dominant"])
                score += s * 0.2
                w += 0.2

            if "trap_hint" in rules:
                s = instruments.instrument_weights.get("鼓", 0)
                score += s * 0.1
                w += 0.1

            if "hyperpop_bright" in rules:
                s = brightness * 0.7 + electronic_hint * 0.3
                score += s * 0.2
                w += 0.2

            if "genre_blend" in rules:
                dom = instruments.dominant_instruments
                s = min(1.0, len(dom) / 4.0)
                score += s * 0.15
                w += 0.15

            if "groove_hint" in rules:
                s = instruments.instrument_weights.get("贝斯", 0) + rhythm.rhythm_energy * 0.5
                score += min(1.0, s) * 0.1
                w += 0.1

            era_scores[era] = score / w if w > 0 else 0.0

        return max(era_scores.items(), key=lambda x: x[1])[0]

    def classify_emotions(self, rhythm: RhythmFeatures, melody: MelodyFeatures,
                          y: np.ndarray, sr: int) -> List[Tuple[str, float]]:
        tempo = rhythm.tempo
        beat_strength = rhythm.beat_strength
        rhythm_energy = rhythm.rhythm_energy
        mode = melody.mode

        spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))
        brightness = min(1.0, spectral_centroid / 4000.0)
        rms = float(np.mean(librosa.feature.rms(y=y)[0]))
        energy = min(1.0, rms * 5)

        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_var = float(np.std(chroma))
        smoothness = 1.0 - min(1.0, chroma_var * 2)
        intensity = min(1.0, (energy * 0.4 + rhythm_energy * 0.3 + beat_strength * 0.3))
        is_major = mode == "大调"

        emotion_scores: Dict[str, float] = {}

        for emotion, rules in EMOTION_RULES.items():
            score = 0.0
            w = 0.0

            if "tempo_high" in rules:
                s = 1.0 if tempo > rules["tempo_high"] else tempo / rules["tempo_high"]
                score += s * 0.2
                w += 0.2

            if "tempo_low" in rules:
                s = 1.0 if tempo < rules["tempo_low"] else max(0.0, 1.0 - (tempo - rules["tempo_low"]) / 50.0)
                score += s * 0.2
                w += 0.2

            if "tempo_mid" in rules:
                lo, hi = rules["tempo_mid"]
                s = 1.0 - min(1.0, abs(max(lo, min(hi, tempo)) - tempo) / 40.0)
                score += s * 0.2
                w += 0.2

            if "mode_major" in rules:
                s = 1.0 if is_major else 0.3
                score += s * 0.2
                w += 0.2

            if "mode_minor" in rules:
                s = 1.0 if not is_major else 0.3
                score += s * 0.2
                w += 0.2

            if "energy_high" in rules:
                s = 1.0 if energy > rules["energy_high"] else energy / max(0.01, rules["energy_high"])
                score += s * 0.2
                w += 0.2

            if "energy_low" in rules:
                s = 1.0 if energy < rules["energy_low"] else max(0.0, 1.0 - (energy - rules["energy_low"]) / 0.5)
                score += s * 0.2
                w += 0.2

            if "energy_mid" in rules:
                lo, hi = rules["energy_mid"]
                s = 1.0 - min(1.0, abs(max(lo, min(hi, energy)) - energy) / 0.4)
                score += s * 0.2
                w += 0.2

            if "brightness_high" in rules:
                s = 1.0 if brightness > rules["brightness_high"] else brightness / max(0.01, rules["brightness_high"])
                score += s * 0.15
                w += 0.15

            if "brightness_low" in rules:
                s = 1.0 if brightness < rules["brightness_low"] else max(0.0, 1.0 - (brightness - rules["brightness_low"]) / 0.5)
                score += s * 0.15
                w += 0.15

            if "intensity_high" in rules:
                s = 1.0 if intensity > rules["intensity_high"] else intensity / max(0.01, rules["intensity_high"])
                score += s * 0.2
                w += 0.2

            if "smoothness_high" in rules:
                s = 1.0 if smoothness > rules["smoothness_high"] else smoothness / max(0.01, rules["smoothness_high"])
                score += s * 0.15
                w += 0.15

            if "spectral_dark" in rules:
                s = 1.0 - brightness
                score += s * 0.15
                w += 0.15

            if "warm_smooth" in rules:
                s = (1.0 - brightness) * 0.4 + smoothness * 0.6
                s = s if s > rules["warm_smooth"] else s / max(0.01, rules["warm_smooth"])
                score += s * 0.15
                w += 0.15

            if "chroma_dissonance" in rules:
                s = chroma_var
                s = s if s > rules["chroma_dissonance"] else s / max(0.01, rules["chroma_dissonance"])
                score += s * 0.15
                w += 0.15

            emotion_scores[emotion] = score / w if w > 0 else 0.0

        sorted_emotions = sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)
        result = [(e, round(s, 3)) for e, s in sorted_emotions[:3] if s > 0.4]
        if not result:
            result = [(sorted_emotions[0][0], round(sorted_emotions[0][1], 3))]
        return result

    def build_feature_vector(self, rhythm: RhythmFeatures, melody: MelodyFeatures,
                             instruments: InstrumentFeatures,
                             genres: List[Tuple[str, float]],
                             emotions: List[Tuple[str, float]],
                             spectral_centroid: float, spectral_bandwidth: float,
                             spectral_rolloff: float, zcr: float, rms: float) -> List[float]:
        vec = []

        vec.append(float(rhythm.tempo) / 200.0)
        vec.append(float(rhythm.rhythm_energy))
        vec.append(float(rhythm.beat_strength))
        vec.append(float(rhythm.pulse_clarity))
        vec.append(float(melody.melody_centroid) / 12.0)
        vec.append(float(melody.melody_variance))
        vec.append(float(melody.pitch_range))
        vec.append(1.0 if melody.mode == "大调" else 0.0)

        all_instruments = ["钢琴", "吉他", "鼓", "贝斯", "小提琴", "人声", "合成器", "管乐器"]
        for inst in all_instruments:
            vec.append(float(instruments.instrument_weights.get(inst, 0.0)))

        all_genres = list(GENRE_RULES.keys())
        genre_score_map = dict(genres)
        for g in all_genres:
            vec.append(float(genre_score_map.get(g, 0.0)))

        all_emotions = list(EMOTION_RULES.keys())
        emo_score_map = dict(emotions)
        for e in all_emotions:
            vec.append(float(emo_score_map.get(e, 0.0)))

        vec.append(min(1.0, spectral_centroid / 5000.0))
        vec.append(min(1.0, spectral_bandwidth / 4000.0))
        vec.append(min(1.0, spectral_rolloff / 8000.0))
        vec.append(float(zcr) * 5)
        vec.append(min(1.0, rms * 5))

        return [round(v, 6) for v in vec]

    def extract_all(self, y: np.ndarray, sr: int) -> AudioFeatureSet:
        rhythm = self.extract_rhythm(y, sr)
        melody = self.extract_melody(y, sr)
        instruments = self.extract_instruments(y, sr)

        genre_tags = self.classify_genre(rhythm, melody, instruments, y, sr)
        era_tag = self.classify_era(rhythm, instruments, y, sr)
        emotion_tags = self.classify_emotions(rhythm, melody, y, sr)

        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc), axis=1)
        chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=self.n_chroma), axis=1)

        spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))
        spectral_bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]))
        spectral_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]))
        zero_crossing_rate = float(np.mean(librosa.feature.zero_crossing_rate(y=y)[0]))
        rms_energy = float(np.mean(librosa.feature.rms(y=y)[0]))

        feature_vector = self.build_feature_vector(
            rhythm, melody, instruments,
            genre_tags, emotion_tags,
            spectral_centroid, spectral_bandwidth,
            spectral_rolloff, zero_crossing_rate, rms_energy
        )

        classification = ClassificationResult(
            genre_tags=genre_tags,
            era_tag=era_tag,
            emotion_tags=emotion_tags
        )

        return AudioFeatureSet(
            rhythm=rhythm,
            melody=melody,
            instruments=instruments,
            classification=classification,
            mfcc_mean=[round(float(v), 4) for v in mfcc],
            chroma_mean=[round(float(v), 4) for v in chroma],
            spectral_centroid=round(spectral_centroid, 3),
            spectral_bandwidth=round(spectral_bandwidth, 3),
            spectral_rolloff=round(spectral_rolloff, 3),
            zero_crossing_rate=round(zero_crossing_rate, 5),
            rms_energy=round(rms_energy, 5),
            feature_vector=feature_vector
        )
