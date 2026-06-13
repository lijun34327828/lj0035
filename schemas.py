from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Tuple
from datetime import datetime


class AudioFileBase(BaseModel):
    filename: str
    file_path: str
    file_size: Optional[int] = None
    duration: Optional[float] = None
    sample_rate: Optional[int] = None
    source_type: str = "upload"
    source_url: Optional[str] = None
    title: Optional[str] = None
    artist: Optional[str] = None


class AudioFileResponse(AudioFileBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True


class AudioFeaturesResponse(BaseModel):
    id: int
    audio_file_id: int

    tempo: Optional[float] = None
    rhythm_energy: Optional[float] = None
    melody_centroid: Optional[float] = None
    melody_variance: Optional[float] = None

    instrument_weights: Dict[str, float] = Field(default_factory=dict)
    genre_tags: List[str] = Field(default_factory=list)
    era_tag: Optional[str] = None
    emotion_tags: List[str] = Field(default_factory=list)

    spectral_centroid: Optional[float] = None
    spectral_bandwidth: Optional[float] = None
    spectral_rolloff: Optional[float] = None
    zero_crossing_rate: Optional[float] = None
    rms_energy: Optional[float] = None

    quality_score: float = 1.0
    has_noise_issues: bool = False
    noise_level: float = 0.0

    mfcc_mean: Optional[List[float]] = None
    chroma_mean: Optional[List[float]] = None

    created_at: datetime

    class Config:
        from_attributes = True


class AudioQualityInfo(BaseModel):
    quality_score: float
    has_noise: bool
    noise_level: float
    is_silent: bool
    distortion_level: float
    issues: List[str]


class AudioAnalysisResult(BaseModel):
    audio_file: AudioFileResponse
    features: AudioFeaturesResponse
    quality: AudioQualityInfo
    chunk_count: int
    processing_time_ms: int


class RecognitionRecordResponse(BaseModel):
    id: int
    audio_file_id: int
    status: str
    processing_time_ms: Optional[int] = None
    error_message: Optional[str] = None

    chunk_count: int = 0
    matched_track_id: Optional[int] = None
    confidence: Optional[float] = None

    recognized_genre: Optional[str] = None
    recognized_era: Optional[str] = None
    recognized_emotions: List[str] = Field(default_factory=list)

    created_at: datetime
    completed_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class SimilarTrackResponse(BaseModel):
    audio_file_id: int
    title: str
    artist: str
    filename: str
    similarity: float
    genre_match: List[str] = Field(default_factory=list)
    emotion_match: List[str] = Field(default_factory=list)
    era_match: bool = False


class UploadURLRequest(BaseModel):
    url: str = Field(..., description="在线音频URL地址")
    title: Optional[str] = None
    artist: Optional[str] = None


class SearchFilterRequest(BaseModel):
    genres: Optional[List[str]] = None
    era: Optional[str] = None
    emotions: Optional[List[str]] = None
    instruments: Optional[List[str]] = None
    tempo_min: Optional[float] = None
    tempo_max: Optional[float] = None
    min_quality: Optional[float] = None
    keyword: Optional[str] = None
    top_k: int = 20


class SearchResultItem(BaseModel):
    audio_file_id: int
    title: str
    artist: str
    filename: str
    duration: Optional[float] = None
    genres: List[str] = Field(default_factory=list)
    era: Optional[str] = None
    emotions: List[str] = Field(default_factory=list)
    instruments: List[str] = Field(default_factory=list)
    tempo: Optional[float] = None
    quality_score: Optional[float] = None
    created_at: Optional[str] = None


class StatisticsResponse(BaseModel):
    total_tracks: int
    tracks_with_features: int
    average_tempo: float
    average_quality: float
    genre_distribution: Dict[str, int] = Field(default_factory=dict)
    era_distribution: Dict[str, int] = Field(default_factory=dict)
    emotion_distribution: Dict[str, int] = Field(default_factory=dict)


class FavoriteTrackCreate(BaseModel):
    audio_file_id: int
    user_id: str = "default"
    note: Optional[str] = None


class FavoriteTrackResponse(BaseModel):
    id: int
    audio_file_id: int
    user_id: str
    note: Optional[str] = None
    created_at: datetime

    audio_file: Optional[AudioFileResponse] = None
    features: Optional[AudioFeaturesResponse] = None

    class Config:
        from_attributes = True


class PlaylistCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = None
    user_id: str = "default"


class PlaylistUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None


class PlaylistResponse(BaseModel):
    id: int
    name: str
    description: Optional[str] = None
    user_id: str
    cover_path: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    track_count: int = 0

    class Config:
        from_attributes = True


class PlaylistWithTracksResponse(PlaylistResponse):
    tracks: List[SearchResultItem] = Field(default_factory=list)


class PlaylistAddTracks(BaseModel):
    audio_file_ids: List[int]


class PlaylistRemoveTracks(BaseModel):
    audio_file_ids: List[int]
