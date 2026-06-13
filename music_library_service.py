from typing import List, Optional
from sqlalchemy.orm import Session
from models import FavoriteTrack, Playlist, AudioFile, AudioFeatures, playlist_tracks
from datetime import datetime
from sqlalchemy import and_, desc


class FavoriteService:
    def __init__(self, db: Session):
        self.db = db

    def add_favorite(self, audio_file_id: int, user_id: str = "default",
                     note: Optional[str] = None) -> FavoriteTrack:
        existing = self.db.query(FavoriteTrack).filter(
            and_(
                FavoriteTrack.audio_file_id == audio_file_id,
                FavoriteTrack.user_id == user_id
            )
        ).first()

        if existing:
            if note is not None:
                existing.note = note
                self.db.commit()
                self.db.refresh(existing)
            return existing

        audio = self.db.query(AudioFile).filter(AudioFile.id == audio_file_id).first()
        if not audio:
            raise ValueError(f"音频文件不存在: {audio_file_id}")

        favorite = FavoriteTrack(
            audio_file_id=audio_file_id,
            user_id=user_id,
            note=note
        )
        self.db.add(favorite)
        self.db.commit()
        self.db.refresh(favorite)
        return favorite

    def remove_favorite(self, audio_file_id: int, user_id: str = "default") -> bool:
        favorite = self.db.query(FavoriteTrack).filter(
            and_(
                FavoriteTrack.audio_file_id == audio_file_id,
                FavoriteTrack.user_id == user_id
            )
        ).first()

        if not favorite:
            return False

        self.db.delete(favorite)
        self.db.commit()
        return True

    def is_favorite(self, audio_file_id: int, user_id: str = "default") -> bool:
        return self.db.query(FavoriteTrack).filter(
            and_(
                FavoriteTrack.audio_file_id == audio_file_id,
                FavoriteTrack.user_id == user_id
            )
        ).first() is not None

    def list_favorites(self, user_id: str = "default",
                       skip: int = 0, limit: int = 100) -> List[FavoriteTrack]:
        return self.db.query(FavoriteTrack).filter(
            FavoriteTrack.user_id == user_id
        ).order_by(desc(FavoriteTrack.created_at)).offset(skip).limit(limit).all()

    def count_favorites(self, user_id: str = "default") -> int:
        return self.db.query(FavoriteTrack).filter(
            FavoriteTrack.user_id == user_id
        ).count()


class PlaylistService:
    def __init__(self, db: Session):
        self.db = db

    def create_playlist(self, name: str, description: Optional[str] = None,
                        user_id: str = "default") -> Playlist:
        existing = self.db.query(Playlist).filter(
            and_(Playlist.name == name, Playlist.user_id == user_id)
        ).first()

        if existing:
            raise ValueError(f"歌单名称已存在: {name}")

        playlist = Playlist(
            name=name,
            description=description,
            user_id=user_id
        )
        self.db.add(playlist)
        self.db.commit()
        self.db.refresh(playlist)
        return playlist

    def update_playlist(self, playlist_id: int, name: Optional[str] = None,
                        description: Optional[str] = None,
                        user_id: str = "default") -> Playlist:
        playlist = self.db.query(Playlist).filter(
            and_(Playlist.id == playlist_id, Playlist.user_id == user_id)
        ).first()

        if not playlist:
            raise ValueError(f"歌单不存在: {playlist_id}")

        if name and name != playlist.name:
            existing = self.db.query(Playlist).filter(
                and_(Playlist.name == name, Playlist.user_id == user_id)
            ).first()
            if existing:
                raise ValueError(f"歌单名称已存在: {name}")
            playlist.name = name

        if description is not None:
            playlist.description = description

        playlist.updated_at = datetime.utcnow()
        self.db.commit()
        self.db.refresh(playlist)
        return playlist

    def delete_playlist(self, playlist_id: int, user_id: str = "default") -> bool:
        playlist = self.db.query(Playlist).filter(
            and_(Playlist.id == playlist_id, Playlist.user_id == user_id)
        ).first()

        if not playlist:
            return False

        self.db.execute(
            playlist_tracks.delete().where(playlist_tracks.c.playlist_id == playlist_id)
        )
        self.db.delete(playlist)
        self.db.commit()
        return True

    def get_playlist(self, playlist_id: int, user_id: str = "default") -> Optional[Playlist]:
        return self.db.query(Playlist).filter(
            and_(Playlist.id == playlist_id, Playlist.user_id == user_id)
        ).first()

    def list_playlists(self, user_id: str = "default",
                       skip: int = 0, limit: int = 100) -> List[Playlist]:
        return self.db.query(Playlist).filter(
            Playlist.user_id == user_id
        ).order_by(desc(Playlist.updated_at)).offset(skip).limit(limit).all()

    def count_playlists(self, user_id: str = "default") -> int:
        return self.db.query(Playlist).filter(Playlist.user_id == user_id).count()

    def add_tracks_to_playlist(self, playlist_id: int, audio_file_ids: List[int],
                               user_id: str = "default") -> Playlist:
        playlist = self.db.query(Playlist).filter(
            and_(Playlist.id == playlist_id, Playlist.user_id == user_id)
        ).first()

        if not playlist:
            raise ValueError(f"歌单不存在: {playlist_id}")

        existing_ids = {t.id for t in playlist.tracks}
        result = self.db.execute(
            playlist_tracks.select().where(playlist_tracks.c.playlist_id == playlist_id)
        ).fetchall()
        current_max = max([r[2] for r in result] + [-1]) if result else -1

        next_idx = current_max + 1
        added = 0

        for fid in audio_file_ids:
            if fid in existing_ids:
                continue

            audio = self.db.query(AudioFile).filter(AudioFile.id == fid).first()
            if not audio:
                continue

            self.db.execute(
                playlist_tracks.insert().values(
                    playlist_id=playlist_id,
                    audio_file_id=fid,
                    order_index=next_idx
                )
            )
            next_idx += 1
            added += 1

        playlist.updated_at = datetime.utcnow()
        self.db.commit()
        self.db.refresh(playlist)
        return playlist

    def remove_tracks_from_playlist(self, playlist_id: int, audio_file_ids: List[int],
                                    user_id: str = "default") -> Playlist:
        playlist = self.db.query(Playlist).filter(
            and_(Playlist.id == playlist_id, Playlist.user_id == user_id)
        ).first()

        if not playlist:
            raise ValueError(f"歌单不存在: {playlist_id}")

        remove_set = set(audio_file_ids)
        result = self.db.execute(
            playlist_tracks.select().where(playlist_tracks.c.playlist_id == playlist_id)
        ).fetchall()

        for row in result:
            pid, fid, _, _ = row
            if fid in remove_set:
                self.db.execute(
                    playlist_tracks.delete().where(
                        and_(
                            playlist_tracks.c.playlist_id == pid,
                            playlist_tracks.c.audio_file_id == fid
                        )
                    )
                )

        remaining = self.db.execute(
            playlist_tracks.select().where(playlist_tracks.c.playlist_id == playlist_id)
        ).fetchall()

        remaining = sorted(remaining, key=lambda r: r[2])
        for idx, row in enumerate(remaining):
            self.db.execute(
                playlist_tracks.update().where(
                    and_(
                        playlist_tracks.c.playlist_id == playlist_id,
                        playlist_tracks.c.audio_file_id == row[1]
                    )
                ).values(order_index=idx)
            )

        playlist.updated_at = datetime.utcnow()
        self.db.commit()
        self.db.refresh(playlist)
        return playlist

    def get_playlist_track_count(self, playlist_id: int) -> int:
        result = self.db.execute(
            playlist_tracks.select().where(playlist_tracks.c.playlist_id == playlist_id)
        ).fetchall()
        return len(result)
