import json
import time
import uuid
import aiofiles
from pathlib import Path
from typing import Optional, List
from datetime import datetime

from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, Query, Form, BackgroundTasks
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from config import settings
from database import get_db
from models import AudioFile, AudioFeatures, RecognitionRecord
from schemas import (
    AudioFileResponse,
    AudioFeaturesResponse,
    AudioQualityInfo,
    AudioAnalysisResult,
    RecognitionRecordResponse,
    SimilarTrackResponse,
    UploadURLRequest,
    SearchFilterRequest,
    SearchResultItem,
    StatisticsResponse,
    FavoriteTrackCreate,
    FavoriteTrackResponse,
    PlaylistCreate,
    PlaylistUpdate,
    PlaylistResponse,
    PlaylistWithTracksResponse,
    PlaylistAddTracks,
    PlaylistRemoveTracks,
)
from audio_processor import AudioProcessor
from feature_extractor import FeatureExtractor
from similarity_matcher import SimilarityMatcher
from audio_downloader import AudioDownloader
from music_library_service import FavoriteService, PlaylistService

router = APIRouter(prefix="/api/v1", tags=["audio"])

audio_processor = AudioProcessor()


def _save_audio_features(
    db: Session,
    audio_file_id: int,
    features,
    quality,
    chunk_count: int
) -> AudioFeatures:
    existing = db.query(AudioFeatures).filter(
        AudioFeatures.audio_file_id == audio_file_id
    ).first()

    if existing:
        feat = existing
    else:
        feat = AudioFeatures(audio_file_id=audio_file_id)
        db.add(feat)

    feat.tempo = features.rhythm.tempo
    feat.rhythm_energy = features.rhythm.rhythm_energy
    feat.melody_centroid = features.melody.melody_centroid
    feat.melody_variance = features.melody.melody_variance

    feat.instrument_weights = features.instruments.instrument_weights
    feat.genre_tags = [g for g, _ in features.classification.genre_tags]
    feat.era_tag = features.classification.era_tag
    feat.emotion_tags = [e for e, _ in features.classification.emotion_tags]

    feat.mfcc_mean = json.dumps(features.mfcc_mean, ensure_ascii=False)
    feat.chroma_mean = json.dumps(features.chroma_mean, ensure_ascii=False)
    feat.spectral_centroid = features.spectral_centroid
    feat.spectral_bandwidth = features.spectral_bandwidth
    feat.spectral_rolloff = features.spectral_rolloff
    feat.zero_crossing_rate = features.zero_crossing_rate
    feat.rms_energy = features.rms_energy

    feat.quality_score = quality.quality_score
    feat.has_noise_issues = quality.has_noise
    feat.noise_level = quality.noise_level

    feat.feature_vector = json.dumps(features.feature_vector, ensure_ascii=False)

    db.commit()
    db.refresh(feat)
    return feat


def _process_audio_file(db: Session, audio_file: AudioFile, file_path: str):
    start_time = time.time()

    record = RecognitionRecord(
        audio_file_id=audio_file.id,
        status="processing",
        chunk_count=0,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    try:
        proc_result = audio_processor.process_audio(file_path)

        audio_file.duration = proc_result["duration"]
        audio_file.sample_rate = proc_result["sr"]
        db.commit()

        extractor = FeatureExtractor(sr=proc_result["sr"])
        features = extractor.extract_all(proc_result["audio"], proc_result["sr"])

        quality = proc_result["quality"]
        chunk_count = proc_result["chunk_count"]

        feat = _save_audio_features(db, audio_file.id, features, quality, chunk_count)

        genres = feat.genre_tags or []
        primary_genre = genres[0] if genres else None

        record.status = "completed"
        record.processing_time_ms = int((time.time() - start_time) * 1000)
        record.chunk_count = chunk_count
        record.recognized_genre = primary_genre
        record.recognized_era = feat.era_tag
        record.recognized_emotions = feat.emotion_tags or []
        record.completed_at = datetime.utcnow()
        db.commit()

    except Exception as e:
        record.status = "failed"
        record.error_message = str(e)
        record.processing_time_ms = int((time.time() - start_time) * 1000)
        record.completed_at = datetime.utcnow()
        db.commit()
        raise


def _audio_file_to_response(audio: AudioFile) -> AudioFileResponse:
    return AudioFileResponse.model_validate(audio)


def _features_to_response(feat: AudioFeatures) -> AudioFeaturesResponse:
    mfcc_list = json.loads(feat.mfcc_mean) if feat.mfcc_mean else None
    chroma_list = json.loads(feat.chroma_mean) if feat.chroma_mean else None

    return AudioFeaturesResponse(
        id=feat.id,
        audio_file_id=feat.audio_file_id,
        tempo=feat.tempo,
        rhythm_energy=feat.rhythm_energy,
        melody_centroid=feat.melody_centroid,
        melody_variance=feat.melody_variance,
        instrument_weights=feat.instrument_weights,
        genre_tags=feat.genre_tags,
        era_tag=feat.era_tag,
        emotion_tags=feat.emotion_tags,
        spectral_centroid=feat.spectral_centroid,
        spectral_bandwidth=feat.spectral_bandwidth,
        spectral_rolloff=feat.spectral_rolloff,
        zero_crossing_rate=feat.zero_crossing_rate,
        rms_energy=feat.rms_energy,
        quality_score=feat.quality_score,
        has_noise_issues=feat.has_noise_issues,
        noise_level=feat.noise_level,
        mfcc_mean=mfcc_list,
        chroma_mean=chroma_list,
        created_at=feat.created_at,
    )


@router.post("/audio/upload", response_model=AudioAnalysisResult)
async def upload_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    artist: Optional[str] = Form(None),
    analyze_now: bool = Form(True),
    db: Session = Depends(get_db),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="缺少文件名")

    ext = Path(file.filename).suffix.lower()
    if ext not in audio_processor.SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的格式: {ext}。支持: {', '.join(sorted(audio_processor.SUPPORTED_FORMATS))}"
        )

    unique_name = f"{uuid.uuid4().hex[:12]}_{file.filename}"
    save_path = settings.UPLOAD_DIR / unique_name

    async with aiofiles.open(save_path, "wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            await f.write(chunk)

    file_size = save_path.stat().st_size

    audio_file = AudioFile(
        filename=unique_name,
        file_path=str(save_path),
        file_size=file_size,
        source_type="upload",
        title=title,
        artist=artist,
    )
    db.add(audio_file)
    db.commit()
    db.refresh(audio_file)

    if not analyze_now:
        record = RecognitionRecord(
            audio_file_id=audio_file.id,
            status="pending",
        )
        db.add(record)
        db.commit()

        return AudioAnalysisResult(
            audio_file=_audio_file_to_response(audio_file),
            features=AudioFeaturesResponse(
                id=0,
                audio_file_id=audio_file.id,
                instrument_weights={},
                genre_tags=[],
                emotion_tags=[],
                created_at=datetime.utcnow(),
            ),
            quality=AudioQualityInfo(
                quality_score=0.0,
                has_noise=False,
                noise_level=0.0,
                is_silent=False,
                distortion_level=0.0,
                issues=["待分析"],
            ),
            chunk_count=0,
            processing_time_ms=0,
        )

    try:
        _process_audio_file(db, audio_file, str(save_path))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"音频处理失败: {str(e)}")

    feat = db.query(AudioFeatures).filter(AudioFeatures.audio_file_id == audio_file.id).first()
    if not feat:
        raise HTTPException(status_code=500, detail="特征保存失败")

    record = db.query(RecognitionRecord).filter(RecognitionRecord.audio_file_id == audio_file.id).first()

    proc_time = record.processing_time_ms if record else 0
    quality = AudioQualityInfo(
        quality_score=feat.quality_score,
        has_noise=feat.has_noise_issues,
        noise_level=feat.noise_level,
        is_silent=False,
        distortion_level=0.0,
        issues=[]
    )

    return AudioAnalysisResult(
        audio_file=_audio_file_to_response(audio_file),
        features=_features_to_response(feat),
        quality=quality,
        chunk_count=record.chunk_count if record else 0,
        processing_time_ms=proc_time,
    )


@router.post("/audio/upload-url", response_model=AudioAnalysisResult)
async def upload_audio_from_url(
    request: UploadURLRequest,
    db: Session = Depends(get_db),
):
    downloader = AudioDownloader()

    try:
        download_result = await downloader.download_audio_with_retry(request.url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"下载失败: {str(e)}")

    file_path = download_result["file_path"]

    audio_file = AudioFile(
        filename=download_result["filename"],
        file_path=file_path,
        file_size=download_result["file_size"],
        source_type="url",
        source_url=request.url,
        title=request.title or download_result["original_filename"],
        artist=request.artist,
    )
    db.add(audio_file)
    db.commit()
    db.refresh(audio_file)

    try:
        _process_audio_file(db, audio_file, file_path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"音频处理失败: {str(e)}")

    feat = db.query(AudioFeatures).filter(AudioFeatures.audio_file_id == audio_file.id).first()
    if not feat:
        raise HTTPException(status_code=500, detail="特征保存失败")

    record = db.query(RecognitionRecord).filter(RecognitionRecord.audio_file_id == audio_file.id).first()
    proc_time = record.processing_time_ms if record else 0

    quality = AudioQualityInfo(
        quality_score=feat.quality_score,
        has_noise=feat.has_noise_issues,
        noise_level=feat.noise_level,
        is_silent=False,
        distortion_level=0.0,
        issues=[]
    )

    return AudioAnalysisResult(
        audio_file=_audio_file_to_response(audio_file),
        features=_features_to_response(feat),
        quality=quality,
        chunk_count=record.chunk_count if record else 0,
        processing_time_ms=proc_time,
    )


@router.post("/audio/{audio_file_id}/analyze", response_model=AudioAnalysisResult)
def analyze_audio(
    audio_file_id: int,
    db: Session = Depends(get_db),
):
    audio = db.query(AudioFile).filter(AudioFile.id == audio_file_id).first()
    if not audio:
        raise HTTPException(status_code=404, detail=f"音频文件不存在: {audio_file_id}")

    if not Path(audio.file_path).exists():
        raise HTTPException(status_code=404, detail="音频文件已丢失或被删除")

    try:
        _process_audio_file(db, audio, audio.file_path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"分析失败: {str(e)}")

    feat = db.query(AudioFeatures).filter(AudioFeatures.audio_file_id == audio.id).first()
    record = db.query(RecognitionRecord).filter(RecognitionRecord.audio_file_id == audio.id).first()

    if not feat:
        raise HTTPException(status_code=500, detail="特征提取失败")

    quality = AudioQualityInfo(
        quality_score=feat.quality_score,
        has_noise=feat.has_noise_issues,
        noise_level=feat.noise_level,
        is_silent=False,
        distortion_level=0.0,
        issues=[]
    )

    return AudioAnalysisResult(
        audio_file=_audio_file_to_response(audio),
        features=_features_to_response(feat),
        quality=quality,
        chunk_count=record.chunk_count if record else 0,
        processing_time_ms=record.processing_time_ms if record else 0,
    )


@router.get("/audio", response_model=List[SearchResultItem])
def list_audio_files(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
):
    audios = db.query(AudioFile).order_by(AudioFile.created_at.desc()).offset(skip).limit(limit).all()

    results = []
    for audio in audios:
        feat = audio.features
        results.append(SearchResultItem(
            audio_file_id=audio.id,
            title=audio.title or audio.filename,
            artist=audio.artist or "未知艺术家",
            filename=audio.filename,
            duration=audio.duration,
            genres=feat.genre_tags if feat else [],
            era=feat.era_tag if feat else None,
            emotions=feat.emotion_tags if feat else [],
            instruments=list((feat.instrument_weights or {}).keys())[:4] if feat else [],
            tempo=feat.tempo if feat else None,
            quality_score=feat.quality_score if feat else None,
            created_at=audio.created_at.isoformat() if audio.created_at else None,
        ))
    return results


@router.get("/audio/{audio_file_id}")
def get_audio_detail(
    audio_file_id: int,
    db: Session = Depends(get_db),
):
    audio = db.query(AudioFile).filter(AudioFile.id == audio_file_id).first()
    if not audio:
        raise HTTPException(status_code=404, detail="音频文件不存在")

    feat = audio.features
    records = audio.recognition_records

    result = {
        "audio_file": _audio_file_to_response(audio).model_dump(),
        "features": _features_to_response(feat).model_dump() if feat else None,
        "recognition_records": [
            RecognitionRecordResponse.model_validate(r).model_dump() for r in records
        ],
    }
    return result


@router.delete("/audio/{audio_file_id}")
def delete_audio(
    audio_file_id: int,
    db: Session = Depends(get_db),
):
    audio = db.query(AudioFile).filter(AudioFile.id == audio_file_id).first()
    if not audio:
        raise HTTPException(status_code=404, detail="音频文件不存在")

    try:
        if Path(audio.file_path).exists():
            Path(audio.file_path).unlink()
    except Exception:
        pass

    db.delete(audio)
    db.commit()
    return {"success": True, "message": "删除成功"}


@router.get("/audio/{audio_file_id}/similar", response_model=List[SimilarTrackResponse])
def get_similar_tracks(
    audio_file_id: int,
    top_k: int = Query(10, ge=1, le=50),
    filter_genre: Optional[str] = None,
    filter_era: Optional[str] = None,
    filter_emotion: Optional[str] = None,
    db: Session = Depends(get_db),
):
    audio = db.query(AudioFile).filter(AudioFile.id == audio_file_id).first()
    if not audio:
        raise HTTPException(status_code=404, detail="音频文件不存在")

    matcher = SimilarityMatcher(db)
    similar = matcher.find_similar(
        audio_file_id=audio_file_id,
        exclude_self=True,
        top_k=top_k,
        filter_genre=filter_genre,
        filter_era=filter_era,
        filter_emotion=filter_emotion,
    )

    return [
        SimilarTrackResponse(
            audio_file_id=s.audio_file_id,
            title=s.title,
            artist=s.artist,
            filename=s.filename,
            similarity=s.similarity,
            genre_match=s.genre_match,
            emotion_match=s.emotion_match,
            era_match=s.era_match,
        )
        for s in similar
    ]


@router.post("/audio/search", response_model=List[SearchResultItem])
def search_audio(
    request: SearchFilterRequest,
    db: Session = Depends(get_db),
):
    matcher = SimilarityMatcher(db)
    tempo_range = None
    if request.tempo_min is not None or request.tempo_max is not None:
        tempo_range = (request.tempo_min or 0, request.tempo_max or 300)

    results = matcher.search_by_filters(
        genres=request.genres,
        era=request.era,
        emotions=request.emotions,
        instruments=request.instruments,
        tempo_range=tempo_range,
        min_quality=request.min_quality,
        keyword=request.keyword,
        top_k=request.top_k,
    )
    return [SearchResultItem(**r) for r in results]


@router.get("/statistics", response_model=StatisticsResponse)
def get_statistics(db: Session = Depends(get_db)):
    matcher = SimilarityMatcher(db)
    stats = matcher.get_statistics()
    return StatisticsResponse(**stats)


@router.post("/favorites", response_model=FavoriteTrackResponse)
def add_favorite(
    request: FavoriteTrackCreate,
    db: Session = Depends(get_db),
):
    service = FavoriteService(db)
    try:
        fav = service.add_favorite(
            audio_file_id=request.audio_file_id,
            user_id=request.user_id,
            note=request.note,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    audio = db.query(AudioFile).filter(AudioFile.id == fav.audio_file_id).first()
    feat = audio.features if audio else None

    return FavoriteTrackResponse(
        id=fav.id,
        audio_file_id=fav.audio_file_id,
        user_id=fav.user_id,
        note=fav.note,
        created_at=fav.created_at,
        audio_file=_audio_file_to_response(audio) if audio else None,
        features=_features_to_response(feat) if feat else None,
    )


@router.delete("/favorites/{audio_file_id}")
def remove_favorite(
    audio_file_id: int,
    user_id: str = Query("default"),
    db: Session = Depends(get_db),
):
    service = FavoriteService(db)
    success = service.remove_favorite(audio_file_id=audio_file_id, user_id=user_id)
    return {"success": success}


@router.get("/favorites", response_model=List[FavoriteTrackResponse])
def list_favorites(
    user_id: str = Query("default"),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
):
    service = FavoriteService(db)
    favs = service.list_favorites(user_id=user_id, skip=skip, limit=limit)

    results = []
    for fav in favs:
        audio = db.query(AudioFile).filter(AudioFile.id == fav.audio_file_id).first()
        feat = audio.features if audio else None
        results.append(FavoriteTrackResponse(
            id=fav.id,
            audio_file_id=fav.audio_file_id,
            user_id=fav.user_id,
            note=fav.note,
            created_at=fav.created_at,
            audio_file=_audio_file_to_response(audio) if audio else None,
            features=_features_to_response(feat) if feat else None,
        ))
    return results


@router.get("/favorites/{audio_file_id}/check")
def check_favorite(
    audio_file_id: int,
    user_id: str = Query("default"),
    db: Session = Depends(get_db),
):
    service = FavoriteService(db)
    is_fav = service.is_favorite(audio_file_id=audio_file_id, user_id=user_id)
    return {"is_favorite": is_fav}


@router.post("/playlists", response_model=PlaylistResponse)
def create_playlist(
    request: PlaylistCreate,
    db: Session = Depends(get_db),
):
    service = PlaylistService(db)
    try:
        pl = service.create_playlist(
            name=request.name,
            description=request.description,
            user_id=request.user_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    track_count = service.get_playlist_track_count(pl.id)
    return PlaylistResponse(
        id=pl.id,
        name=pl.name,
        description=pl.description,
        user_id=pl.user_id,
        cover_path=pl.cover_path,
        created_at=pl.created_at,
        updated_at=pl.updated_at,
        track_count=track_count,
    )


@router.get("/playlists", response_model=List[PlaylistResponse])
def list_playlists(
    user_id: str = Query("default"),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
):
    service = PlaylistService(db)
    playlists = service.list_playlists(user_id=user_id, skip=skip, limit=limit)

    results = []
    for pl in playlists:
        track_count = service.get_playlist_track_count(pl.id)
        results.append(PlaylistResponse(
            id=pl.id,
            name=pl.name,
            description=pl.description,
            user_id=pl.user_id,
            cover_path=pl.cover_path,
            created_at=pl.created_at,
            updated_at=pl.updated_at,
            track_count=track_count,
        ))
    return results


@router.get("/playlists/{playlist_id}", response_model=PlaylistWithTracksResponse)
def get_playlist(
    playlist_id: int,
    user_id: str = Query("default"),
    db: Session = Depends(get_db),
):
    service = PlaylistService(db)
    pl = service.get_playlist(playlist_id=playlist_id, user_id=user_id)
    if not pl:
        raise HTTPException(status_code=404, detail="歌单不存在")

    track_count = service.get_playlist_track_count(pl.id)
    tracks = []
    for audio in pl.tracks:
        feat = audio.features
        tracks.append(SearchResultItem(
            audio_file_id=audio.id,
            title=audio.title or audio.filename,
            artist=audio.artist or "未知艺术家",
            filename=audio.filename,
            duration=audio.duration,
            genres=feat.genre_tags if feat else [],
            era=feat.era_tag if feat else None,
            emotions=feat.emotion_tags if feat else [],
            instruments=list((feat.instrument_weights or {}).keys())[:4] if feat else [],
            tempo=feat.tempo if feat else None,
            quality_score=feat.quality_score if feat else None,
            created_at=audio.created_at.isoformat() if audio.created_at else None,
        ))

    return PlaylistWithTracksResponse(
        id=pl.id,
        name=pl.name,
        description=pl.description,
        user_id=pl.user_id,
        cover_path=pl.cover_path,
        created_at=pl.created_at,
        updated_at=pl.updated_at,
        track_count=track_count,
        tracks=tracks,
    )


@router.put("/playlists/{playlist_id}", response_model=PlaylistResponse)
def update_playlist(
    playlist_id: int,
    request: PlaylistUpdate,
    user_id: str = Query("default"),
    db: Session = Depends(get_db),
):
    service = PlaylistService(db)
    try:
        pl = service.update_playlist(
            playlist_id=playlist_id,
            name=request.name,
            description=request.description,
            user_id=user_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    track_count = service.get_playlist_track_count(pl.id)
    return PlaylistResponse(
        id=pl.id,
        name=pl.name,
        description=pl.description,
        user_id=pl.user_id,
        cover_path=pl.cover_path,
        created_at=pl.created_at,
        updated_at=pl.updated_at,
        track_count=track_count,
    )


@router.delete("/playlists/{playlist_id}")
def delete_playlist(
    playlist_id: int,
    user_id: str = Query("default"),
    db: Session = Depends(get_db),
):
    service = PlaylistService(db)
    success = service.delete_playlist(playlist_id=playlist_id, user_id=user_id)
    if not success:
        raise HTTPException(status_code=404, detail="歌单不存在")
    return {"success": True}


@router.post("/playlists/{playlist_id}/tracks", response_model=PlaylistWithTracksResponse)
def add_tracks_to_playlist(
    playlist_id: int,
    request: PlaylistAddTracks,
    user_id: str = Query("default"),
    db: Session = Depends(get_db),
):
    service = PlaylistService(db)
    try:
        pl = service.add_tracks_to_playlist(
            playlist_id=playlist_id,
            audio_file_ids=request.audio_file_ids,
            user_id=user_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return get_playlist(playlist_id, user_id, db)


@router.delete("/playlists/{playlist_id}/tracks", response_model=PlaylistWithTracksResponse)
def remove_tracks_from_playlist(
    playlist_id: int,
    request: PlaylistRemoveTracks,
    user_id: str = Query("default"),
    db: Session = Depends(get_db),
):
    service = PlaylistService(db)
    try:
        pl = service.remove_tracks_from_playlist(
            playlist_id=playlist_id,
            audio_file_ids=request.audio_file_ids,
            user_id=user_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return get_playlist(playlist_id, user_id, db)
