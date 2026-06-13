import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from sqlalchemy.orm import Session
from models import AudioFile, AudioFeatures
import json
from config import settings
from collections import defaultdict


@dataclass
class SimilarTrack:
    audio_file_id: int
    title: str
    artist: str
    filename: str
    similarity: float
    genre_match: List[str]
    emotion_match: List[str]
    era_match: bool


class SimilarityMatcher:
    def __init__(self, db: Session):
        self.db = db
        self.top_k = settings.SIMILARITY_TOP_K

    def _parse_vector(self, vec_str: Optional[str]) -> np.ndarray:
        if not vec_str:
            return np.array([])
        try:
            data = json.loads(vec_str)
            return np.array(data, dtype=np.float32)
        except (json.JSONDecodeError, TypeError):
            return np.array([])

    def cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        if len(v1) == 0 or len(v2) == 0:
            return 0.0
        if len(v1) != len(v2):
            min_len = min(len(v1), len(v2))
            v1 = v1[:min_len]
            v2 = v2[:min_len]
        dot = np.dot(v1, v2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 < 1e-8 or norm2 < 1e-8:
            return 0.0
        return float(dot / (norm1 * norm2))

    def weighted_similarity(self, target_features: AudioFeatures,
                            candidate_features: AudioFeatures) -> Tuple[float, Dict]:
        detail = {}

        target_vec = self._parse_vector(target_features.feature_vector)
        candidate_vec = self._parse_vector(candidate_features.feature_vector)
        vec_sim = self.cosine_similarity(target_vec, candidate_vec)
        detail["feature_vector_similarity"] = round(vec_sim, 4)

        tempo_sim = 0.0
        if target_features.tempo and candidate_features.tempo:
            tempo_diff = abs(target_features.tempo - candidate_features.tempo)
            tempo_sim = max(0.0, 1.0 - tempo_diff / 80.0)
        detail["tempo_similarity"] = round(tempo_sim, 4)

        genre_sim = 0.0
        genre_match = []
        target_genres = set(target_features.genre_tags) if isinstance(target_features.genre_tags, list) else set()
        candidate_genres = set(candidate_features.genre_tags) if isinstance(candidate_features.genre_tags, list) else set()
        if target_genres and candidate_genres:
            common = target_genres & candidate_genres
            genre_match = list(common)
            union = target_genres | candidate_genres
            genre_sim = len(common) / len(union) if union else 0.0
        detail["genre_similarity"] = round(genre_sim, 4)
        detail["genre_match"] = genre_match

        emotion_sim = 0.0
        emotion_match = []
        target_emotions = set(target_features.emotion_tags) if isinstance(target_features.emotion_tags, list) else set()
        candidate_emotions = set(candidate_features.emotion_tags) if isinstance(candidate_features.emotion_tags, list) else set()
        if target_emotions and candidate_emotions:
            common = target_emotions & candidate_emotions
            emotion_match = list(common)
            union = target_emotions | candidate_emotions
            emotion_sim = len(common) / len(union) if union else 0.0
        detail["emotion_similarity"] = round(emotion_sim, 4)
        detail["emotion_match"] = emotion_match

        era_sim = 0.0
        era_match = False
        if target_features.era_tag and candidate_features.era_tag:
            era_match = (target_features.era_tag == candidate_features.era_tag)
            if era_match:
                era_sim = 1.0
            else:
                try:
                    t_year = int(target_features.era_tag.replace("s", ""))
                    c_year = int(candidate_features.era_tag.replace("s", ""))
                    era_diff = abs(t_year - c_year) / 10.0
                    era_sim = max(0.0, 1.0 - era_diff / 6.0)
                except (ValueError, AttributeError):
                    era_sim = 0.3
        detail["era_similarity"] = round(era_sim, 4)
        detail["era_match"] = era_match

        rhythm_sim = 0.0
        if target_features.rhythm_energy is not None and candidate_features.rhythm_energy is not None:
            rhythm_diff = abs(target_features.rhythm_energy - candidate_features.rhythm_energy)
            rhythm_sim = 1.0 - rhythm_sim if False else max(0.0, 1.0 - rhythm_diff)
        detail["rhythm_similarity"] = round(rhythm_sim, 4)

        instrument_sim = 0.0
        try:
            t_inst = target_features.instrument_weights or {}
            c_inst = candidate_features.instrument_weights or {}
            all_keys = set(t_inst.keys()) | set(c_inst.keys())
            if all_keys:
                sim_sum = 0.0
                for k in all_keys:
                    tv = t_inst.get(k, 0.0)
                    cv = c_inst.get(k, 0.0)
                    sim_sum += 1.0 - abs(tv - cv)
                instrument_sim = sim_sum / len(all_keys)
        except (TypeError, AttributeError):
            pass
        detail["instrument_similarity"] = round(instrument_sim, 4)

        weights = {
            "feature_vector_similarity": 0.30,
            "tempo_similarity": 0.10,
            "genre_similarity": 0.20,
            "emotion_similarity": 0.15,
            "era_similarity": 0.10,
            "rhythm_similarity": 0.05,
            "instrument_similarity": 0.10,
        }

        total = 0.0
        for key, w in weights.items():
            total += detail.get(key, 0.0) * w

        total = round(max(0.0, min(1.0, total)), 4)
        return total, detail

    def find_similar(self, audio_file_id: int,
                     exclude_self: bool = True,
                     top_k: Optional[int] = None,
                     filter_genre: Optional[str] = None,
                     filter_era: Optional[str] = None,
                     filter_emotion: Optional[str] = None) -> List[SimilarTrack]:
        top_k = top_k or self.top_k

        target = self.db.query(AudioFeatures).filter(
            AudioFeatures.audio_file_id == audio_file_id
        ).first()

        if not target:
            return []

        query = self.db.query(AudioFeatures).join(AudioFile)
        if exclude_self:
            query = query.filter(AudioFeatures.audio_file_id != audio_file_id)

        all_candidates = query.all()

        if filter_genre:
            all_candidates = [
                c for c in all_candidates
                if filter_genre in (c.genre_tags or [])
            ]

        if filter_era:
            all_candidates = [
                c for c in all_candidates
                if c.era_tag == filter_era
            ]

        if filter_emotion:
            all_candidates = [
                c for c in all_candidates
                if filter_emotion in (c.emotion_tags or [])
            ]

        scored = []
        for candidate in all_candidates:
            sim, detail = self.weighted_similarity(target, candidate)
            if candidate.audio_file:
                scored.append((candidate, sim, detail))

        scored.sort(key=lambda x: x[1], reverse=True)
        top_results = scored[:top_k]

        result = []
        for feat, sim, detail in top_results:
            audio = feat.audio_file
            result.append(SimilarTrack(
                audio_file_id=audio.id,
                title=audio.title or audio.filename,
                artist=audio.artist or "未知艺术家",
                filename=audio.filename,
                similarity=sim,
                genre_match=detail.get("genre_match", []),
                emotion_match=detail.get("emotion_match", []),
                era_match=detail.get("era_match", False)
            ))

        return result

    def search_by_filters(self,
                          genres: Optional[List[str]] = None,
                          era: Optional[str] = None,
                          emotions: Optional[List[str]] = None,
                          instruments: Optional[List[str]] = None,
                          tempo_range: Optional[Tuple[float, float]] = None,
                          min_quality: Optional[float] = None,
                          keyword: Optional[str] = None,
                          top_k: Optional[int] = None) -> List[Dict]:
        top_k = top_k or self.top_k

        query = self.db.query(AudioFile).join(AudioFeatures)

        if keyword:
            kw = f"%{keyword}%"
            query = query.filter(
                (AudioFile.title.like(kw)) |
                (AudioFile.artist.like(kw)) |
                (AudioFile.filename.like(kw))
            )

        results = query.all()
        filtered = []

        for audio in results:
            feat = audio.features
            if not feat:
                continue

            if min_quality is not None and (feat.quality_score or 0) < min_quality:
                continue

            if tempo_range and feat.tempo:
                t_min, t_max = tempo_range
                if not (t_min <= feat.tempo <= t_max):
                    continue

            if genres:
                f_genres = feat.genre_tags or []
                if not any(g in f_genres for g in genres):
                    continue

            if era and feat.era_tag != era:
                continue

            if emotions:
                f_emotions = feat.emotion_tags or []
                if not any(e in f_emotions for e in emotions):
                    continue

            if instruments:
                f_insts = list((feat.instrument_weights or {}).keys())
                if not any(inst in f_insts for inst in instruments):
                    continue

            filtered.append({
                "audio_file_id": audio.id,
                "title": audio.title or audio.filename,
                "artist": audio.artist or "未知艺术家",
                "filename": audio.filename,
                "duration": audio.duration,
                "genres": feat.genre_tags or [],
                "era": feat.era_tag,
                "emotions": feat.emotion_tags or [],
                "instruments": list((feat.instrument_weights or {}).keys())[:4],
                "tempo": feat.tempo,
                "quality_score": feat.quality_score,
                "created_at": audio.created_at.isoformat() if audio.created_at else None
            })

        filtered.sort(key=lambda x: x.get("created_at", "") or "", reverse=True)
        return filtered[:top_k]

    def get_statistics(self) -> Dict:
        total_tracks = self.db.query(AudioFile).count()
        total_with_features = self.db.query(AudioFeatures).count()

        genre_counter = defaultdict(int)
        era_counter = defaultdict(int)
        emotion_counter = defaultdict(int)

        all_features = self.db.query(AudioFeatures).all()
        for feat in all_features:
            for g in (feat.genre_tags or []):
                genre_counter[g] += 1
            if feat.era_tag:
                era_counter[feat.era_tag] += 1
            for e in (feat.emotion_tags or []):
                emotion_counter[e] += 1

        avg_tempo = 0.0
        avg_quality = 0.0
        tempo_count = 0
        quality_count = 0

        for feat in all_features:
            if feat.tempo:
                avg_tempo += feat.tempo
                tempo_count += 1
            if feat.quality_score:
                avg_quality += feat.quality_score
                quality_count += 1

        return {
            "total_tracks": total_tracks,
            "tracks_with_features": total_with_features,
            "average_tempo": round(avg_tempo / tempo_count, 2) if tempo_count else 0,
            "average_quality": round(avg_quality / quality_count, 4) if quality_count else 0,
            "genre_distribution": dict(sorted(genre_counter.items(), key=lambda x: x[1], reverse=True)),
            "era_distribution": dict(sorted(era_counter.items(), key=lambda x: x[1], reverse=True)),
            "emotion_distribution": dict(sorted(emotion_counter.items(), key=lambda x: x[1], reverse=True)),
        }
