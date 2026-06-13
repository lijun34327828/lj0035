import httpx
import asyncio
import re
import os
from pathlib import Path
from typing import Optional, Tuple, Dict
from urllib.parse import urlparse, unquote
from config import settings
import uuid
import mimetypes


SUPPORTED_AUDIO_MIMES = {
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/flac": ".flac",
    "audio/ogg": ".ogg",
    "audio/vorbis": ".ogg",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/x-ms-wma": ".wma",
    "audio/webm": ".webm",
    "application/octet-stream": None,
}


class AudioDownloader:
    def __init__(self):
        self.upload_dir = settings.UPLOAD_DIR
        self.max_file_size = 50 * 1024 * 1024
        self.timeout = 120.0
        self.chunk_size = 8192

    def is_valid_url(self, url: str) -> bool:
        if not url or not url.startswith(("http://", "https://")):
            return False
        try:
            result = urlparse(url)
            return all([result.scheme, result.netloc])
        except Exception:
            return False

    def _extract_filename(self, url: str, content_disposition: Optional[str] = None,
                          content_type: Optional[str] = None) -> Tuple[str, str]:
        filename = None

        if content_disposition:
            cd_match = re.search(r'filename\*=UTF-8\'\'(.+?)(?:;|$)', content_disposition, re.IGNORECASE)
            if cd_match:
                filename = unquote(cd_match.group(1))
            else:
                cd_match = re.search(r'filename="?(.+?)"?(?:;|$)', content_disposition, re.IGNORECASE)
                if cd_match:
                    filename = cd_match.group(1)

        if not filename:
            path = urlparse(url).path
            filename = unquote(os.path.basename(path))

        if not filename or "." not in filename:
            ext = None
            if content_type:
                ext = SUPPORTED_AUDIO_MIMES.get(content_type.split(";")[0].strip())
            filename = f"audio_{uuid.uuid4().hex[:8]}{ext or '.mp3'}"
        else:
            name, ext = os.path.splitext(filename)
            if not ext and content_type:
                mime_ext = SUPPORTED_AUDIO_MIMES.get(content_type.split(";")[0].strip())
                if mime_ext:
                    ext = mime_ext
            if not ext:
                ext = ".mp3"
            filename = f"{name}{ext}"

        filename = re.sub(r'[\\/:*?"<>|]', '_', filename)
        if len(filename) > 200:
            name, ext = os.path.splitext(filename)
            filename = f"{name[:180]}{ext}"

        return filename, (os.path.splitext(filename)[1]).lower()

    def _is_supported_extension(self, ext: str) -> bool:
        return ext in {'.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac', '.wma', '.webm'}

    async def download_audio(self, url: str) -> Dict:
        if not self.is_valid_url(url):
            raise ValueError(f"无效的URL地址: {url}")

        try:
            async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as client:
                async with client.stream("GET", url) as response:
                    if response.status_code >= 400:
                        raise ValueError(f"下载失败，HTTP状态码: {response.status_code}")

                    content_length = response.headers.get("Content-Length")
                    if content_length:
                        try:
                            size = int(content_length)
                            if size > self.max_file_size:
                                raise ValueError(
                                    f"文件过大({size/1024/1024:.1f}MB)，最大支持{self.max_file_size/1024/1024:.0f}MB"
                                )
                        except ValueError:
                            pass

                    content_type = response.headers.get("Content-Type", "")
                    content_disposition = response.headers.get("Content-Disposition")

                    filename, ext = self._extract_filename(url, content_disposition, content_type)

                    if content_type and content_type.split(";")[0].strip() in SUPPORTED_AUDIO_MIMES:
                        mime_ext = SUPPORTED_AUDIO_MIMES[content_type.split(";")[0].strip()]
                        if mime_ext and ext != mime_ext:
                            ext = mime_ext
                            name, _ = os.path.splitext(filename)
                            filename = f"{name}{ext}"

                    if not self._is_supported_extension(ext):
                        pass

                    unique_name = f"{uuid.uuid4().hex[:12]}_{filename}"
                    save_path = self.upload_dir / unique_name

                    downloaded = 0
                    with open(save_path, "wb") as f:
                        async for chunk in response.aiter_bytes():
                            f.write(chunk)
                            downloaded += len(chunk)
                            if downloaded > self.max_file_size:
                                f.close()
                                save_path.unlink(missing_ok=True)
                                raise ValueError("文件过大，超出大小限制")

                    if downloaded < 1024:
                        save_path.unlink(missing_ok=True)
                        raise ValueError("下载内容过小，可能不是有效的音频文件")

                    actual_ext = os.path.splitext(str(save_path))[1].lower()
                    if not self._is_supported_extension(actual_ext):
                        guess_type, _ = mimetypes.guess_type(str(save_path))
                        if guess_type and guess_type in SUPPORTED_AUDIO_MIMES:
                            correct_ext = SUPPORTED_AUDIO_MIMES[guess_type] or actual_ext
                            new_path = save_path.with_suffix(correct_ext)
                            save_path.rename(new_path)
                            save_path = new_path
                            actual_ext = correct_ext

                    file_size = save_path.stat().st_size

                    return {
                        "success": True,
                        "file_path": str(save_path),
                        "filename": unique_name,
                        "original_filename": filename,
                        "file_size": file_size,
                        "source_url": url,
                        "extension": actual_ext,
                        "downloaded_bytes": downloaded,
                    }

        except httpx.TimeoutException:
            raise ValueError("下载超时，请检查网络连接或尝试其他链接")
        except httpx.ConnectError:
            raise ValueError("无法连接到服务器，请检查URL是否正确")
        except httpx.HTTPError as e:
            raise ValueError(f"HTTP请求错误: {str(e)}")

    async def download_audio_with_retry(self, url: str, max_retries: int = 2) -> Dict:
        last_error = None
        for attempt in range(max_retries + 1):
            try:
                return await self.download_audio(url)
            except ValueError as e:
                last_error = e
                if "URL地址" in str(e) or "HTTP状态码" in str(e):
                    raise
                if attempt < max_retries:
                    await asyncio.sleep(1 * (attempt + 1))
                    continue
        raise last_error
