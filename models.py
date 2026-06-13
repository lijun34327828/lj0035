from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, ForeignKey, Text, Table
from sqlalchemy.orm import relationship
from datetime import datetime
from database import Base
import json


class AudioFile(Base):
    __tablename__ = "audio_files"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(500), nullable=False)
    file_path = Column(String(1000), nullable=False)
    file_size = Column(Integer)
    duration = Column(Float)
    sample_rate = Column(Integer)
    source_type = Column(String(50), default="upload")
    source_url = Column(String(1000))
    title = Column(String(500))
    artist = Column(String(200))
    created_at = Column(DateTime, default=datetime.utcnow)

    features = relationship("AudioFeatures", back_populates="audio_file", uselist=False, cascade="all, delete-orphan")
    recognition_records = relationship("RecognitionRecord", back_populates="audio_file", cascade="all, delete-orphan")


class AudioFeatures(Base):
    __tablename__ = "audio_features"

    id = Column(Integer, primary_key=True, index=True)
    audio_file_id = Column(Integer, ForeignKey("audio_files.id"), unique=True, nullable=False)

    tempo = Column(Float)
    rhythm_energy = Column(Float)
    melody_centroid = Column(Float)
    melody_variance = Column(Float)

    _instrument_weights = Column("instrument_weights", Text, default="{}")
    _genre_tags = Column("genre_tags", Text, default="[]")
    _era_tag = Column("era_tag", String(50))
    _emotion_tags = Column("emotion_tags", Text, default="[]")

    mfcc_mean = Column(Text)
    chroma_mean = Column(Text)
    spectral_centroid = Column(Float)
    spectral_bandwidth = Column(Float)
    spectral_rolloff = Column(Float)
    zero_crossing_rate = Column(Float)
    rms_energy = Column(Float)

    quality_score = Column(Float, default=1.0)
    has_noise_issues = Column(Boolean, default=False)
    noise_level = Column(Float, default=0.0)

    feature_vector = Column(Text)

    created_at = Column(DateTime, default=datetime.utcnow)

    audio_file = relationship("AudioFile", back_populates="features")

    @property
    def instrument_weights(self):
        return json.loads(self._instrument_weights) if self._instrument_weights else {}

    @instrument_weights.setter
    def instrument_weights(self, value):
        self._instrument_weights = json.dumps(value, ensure_ascii=False)

    @property
    def genre_tags(self):
        return json.loads(self._genre_tags) if self._genre_tags else []

    @genre_tags.setter
    def genre_tags(self, value):
        self._genre_tags = json.dumps(value, ensure_ascii=False)

    @property
    def era_tag(self):
        return self._era_tag

    @era_tag.setter
    def era_tag(self, value):
        self._era_tag = value

    @property
    def emotion_tags(self):
        return json.loads(self._emotion_tags) if self._emotion_tags else []

    @emotion_tags.setter
    def emotion_tags(self, value):
        self._emotion_tags = json.dumps(value, ensure_ascii=False)


class RecognitionRecord(Base):
    __tablename__ = "recognition_records"

    id = Column(Integer, primary_key=True, index=True)
    audio_file_id = Column(Integer, ForeignKey("audio_files.id"), nullable=False)
    status = Column(String(50), default="pending")
    processing_time_ms = Column(Integer)
    error_message = Column(Text)

    chunk_count = Column(Integer, default=0)
    matched_track_id = Column(Integer)
    confidence = Column(Float)

    recognized_genre = Column(String(100))
    recognized_era = Column(String(50))
    _recognized_emotions = Column("recognized_emotions", Text, default="[]")

    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime)

    audio_file = relationship("AudioFile", back_populates="recognition_records")

    @property
    def recognized_emotions(self):
        return json.loads(self._recognized_emotions) if self._recognized_emotions else []

    @recognized_emotions.setter
    def recognized_emotions(self, value):
        self._recognized_emotions = json.dumps(value, ensure_ascii=False)


class FavoriteTrack(Base):
    __tablename__ = "favorite_tracks"

    id = Column(Integer, primary_key=True, index=True)
    audio_file_id = Column(Integer, ForeignKey("audio_files.id"), nullable=False)
    user_id = Column(String(100), default="default")
    note = Column(String(500))
    created_at = Column(DateTime, default=datetime.utcnow)

    audio_file = relationship("AudioFile")


playlist_tracks = Table(
    "playlist_tracks",
    Base.metadata,
    Column("playlist_id", Integer, ForeignKey("playlists.id"), primary_key=True),
    Column("audio_file_id", Integer, ForeignKey("audio_files.id"), primary_key=True),
    Column("order_index", Integer, default=0),
    Column("added_at", DateTime, default=datetime.utcnow),
)


class Playlist(Base):
    __tablename__ = "playlists"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    description = Column(Text)
    user_id = Column(String(100), default="default")
    cover_path = Column(String(1000))
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    tracks = relationship("AudioFile", secondary=playlist_tracks, order_by="playlist_tracks.c.order_index")
