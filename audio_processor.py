import librosa
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass
from config import settings
import warnings
import traceback

warnings.filterwarnings("ignore")


@dataclass
class AudioChunk:
    audio: np.ndarray
    sr: int
    start_time: float
    end_time: float
    index: int


@dataclass
class AudioQuality:
    quality_score: float
    has_noise: bool
    noise_level: float
    is_silent: bool
    distortion_level: float
    issues: List[str]


class AudioProcessor:
    SUPPORTED_FORMATS = {'.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac', '.wma'}

    def __init__(self):
        self.target_sr = settings.SAMPLE_RATE
        self.max_duration = settings.MAX_FILE_DURATION
        self.chunk_duration = settings.CHUNK_DURATION

    def validate_format(self, filepath: str) -> bool:
        ext = Path(filepath).suffix.lower()
        return ext in self.SUPPORTED_FORMATS

    def load_audio(self, filepath: str) -> Tuple[np.ndarray, int]:
        try:
            y, sr = librosa.load(filepath, sr=self.target_sr, mono=True)
            return y, sr
        except Exception as e:
            raise ValueError(f"无法加载音频文件: {str(e)}")

    def check_duration(self, y: np.ndarray, sr: int) -> Tuple[bool, float]:
        duration = len(y) / sr
        if duration > self.max_duration:
            return False, duration
        return True, duration

    def trim_audio(self, y: np.ndarray, sr: int) -> Tuple[np.ndarray, float]:
        y_trimmed, _ = librosa.effects.trim(y, top_db=30)
        trimmed_duration = len(y_trimmed) / sr
        return y_trimmed, trimmed_duration

    def split_into_chunks(self, y: np.ndarray, sr: int) -> List[AudioChunk]:
        duration = len(y) / sr
        if duration <= self.chunk_duration:
            return [AudioChunk(audio=y, sr=sr, start_time=0.0, end_time=duration, index=0)]

        chunks = []
        samples_per_chunk = int(self.chunk_duration * sr)
        hop_samples = int(self.chunk_duration * sr * 0.5)

        idx = 0
        start = 0
        while start < len(y):
            end = min(start + samples_per_chunk, len(y))
            chunk_audio = y[start:end]
            start_time = start / sr
            end_time = end / sr

            if len(chunk_audio) >= int(0.5 * sr):
                chunks.append(AudioChunk(
                    audio=chunk_audio,
                    sr=sr,
                    start_time=start_time,
                    end_time=end_time,
                    index=idx
                ))
                idx += 1

            start += hop_samples
            if end >= len(y):
                break

        return chunks

    def analyze_quality(self, y: np.ndarray, sr: int) -> AudioQuality:
        issues = []

        if len(y) == 0:
            return AudioQuality(0.0, False, 1.0, True, 0.0, ["空音频文件"])

        rms = librosa.feature.rms(y=y)[0]
        rms_mean = np.mean(rms)
        rms_std = np.std(rms)

        is_silent = rms_mean < 0.005
        if is_silent:
            issues.append("音频过于安静或静音")

        zcr = librosa.feature.zero_crossing_rate(y=y)[0]
        zcr_mean = np.mean(zcr)

        noise_level = 0.0
        has_noise = False

        if zcr_mean > 0.3:
            noise_level = min(1.0, (zcr_mean - 0.2) / 0.5)
            has_noise = True
            issues.append("检测到高频噪声")

        if rms_std > 0.3 * (rms_mean + 1e-6):
            noise_level = max(noise_level, 0.3)
            has_noise = True
            issues.append("音量波动过大")

        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        centroid_variance = np.std(spectral_centroids) / (np.mean(spectral_centroids) + 1e-6)

        if centroid_variance > 2.0:
            noise_level = max(noise_level, 0.4)
            has_noise = True
            issues.append("频谱不稳定")

        distortion_level = 0.0
        peak_ratio = np.max(np.abs(y)) / (rms_mean + 1e-6)
        if peak_ratio < 2.0:
            distortion_level = min(1.0, (2.0 - peak_ratio))
            if distortion_level > 0.3:
                issues.append("可能存在削波失真")

        quality_score = 1.0
        quality_score -= noise_level * 0.4
        quality_score -= distortion_level * 0.3
        if is_silent:
            quality_score *= 0.1
        quality_score = max(0.0, min(1.0, quality_score))

        if not is_silent and not has_noise and distortion_level < 0.2:
            issues.append("音频质量良好")

        return AudioQuality(
            quality_score=quality_score,
            has_noise=has_noise,
            noise_level=noise_level,
            is_silent=is_silent,
            distortion_level=distortion_level,
            issues=issues
        )

    def denoise_audio(self, y: np.ndarray, sr: int, quality: AudioQuality) -> np.ndarray:
        y_processed = y.copy()

        if quality.is_silent:
            return y_processed

        if quality.noise_level > 0.3:
            try:
                S_full, phase = librosa.magphase(librosa.stft(y_processed))
                S_filter = librosa.decompose.nn_filter(
                    S_full,
                    aggregate=np.median,
                    metric='cosine',
                    width=int(librosa.time_to_frames(0.5, sr=sr))
                )
                S_full = np.minimum(S_full, S_filter)
                y_processed = librosa.istft(S_full * phase)
            except Exception:
                pass

        if quality.distortion_level > 0.3:
            y_processed = librosa.effects.harmonic(y=y_processed, margin=1.0)

        if len(y_processed) < len(y):
            pad_len = len(y) - len(y_processed)
            y_processed = np.pad(y_processed, (0, pad_len), mode='constant')
        elif len(y_processed) > len(y):
            y_processed = y_processed[:len(y)]

        return y_processed

    def process_audio(self, filepath: str) -> dict:
        if not self.validate_format(filepath):
            raise ValueError(f"不支持的音频格式。支持: {', '.join(self.SUPPORTED_FORMATS)}")

        if not Path(filepath).exists():
            raise FileNotFoundError(f"文件不存在: {filepath}")

        y, sr = self.load_audio(filepath)

        valid, duration = self.check_duration(y, sr)
        if not valid:
            raise ValueError(
                f"音频时长({duration:.1f}秒)超过限制({self.max_duration}秒)，请上传更短的音频文件"
            )

        y_trimmed, trimmed_duration = self.trim_audio(y, sr)

        quality = self.analyze_quality(y_trimmed, sr)

        if quality.quality_score < settings.MIN_AUDIO_QUALITY and not quality.is_silent:
            y_trimmed = self.denoise_audio(y_trimmed, sr, quality)
            quality = self.analyze_quality(y_trimmed, sr)

        chunks = self.split_into_chunks(y_trimmed, sr)

        return {
            "audio": y_trimmed,
            "sr": sr,
            "duration": trimmed_duration,
            "original_duration": duration,
            "quality": quality,
            "chunks": chunks,
            "chunk_count": len(chunks)
        }
