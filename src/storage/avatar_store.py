"""头像存储：按身份键落盘，不写数据库。

头像是一张裁剪过的小图，放用户表里会污染记录，放对象存储又要为它单独
配一套生命周期。本地部署下按 owner_key 的摘要命名落盘最简单：文件名不含
原始身份键，读取时也只需要一次哈希。

安全边界：只接受 PNG / JPEG / WebP 的魔数，大小上限 2MB。前端会先裁成
256×256 再上传，这里的限制是给绕过前端的调用方兜底。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

#: 单张头像的最大字节数。256×256 的 WebP 通常不到 40KB，2MB 已经非常宽松。
MAX_AVATAR_BYTES = 2 * 1024 * 1024

AVATAR_DIR = Path("data/avatars")


def _file_stem(owner_key: str) -> str:
    return hashlib.sha256(owner_key.encode("utf-8")).hexdigest()[:40]


def _path(owner_key: str) -> Path:
    return AVATAR_DIR / f"{_file_stem(owner_key)}.bin"


def detect_image_mime(data: bytes) -> str | None:
    """按魔数判断图片类型。扩展名与 Content-Type 都不可信，只看字节。"""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def save_avatar(owner_key: str, data: bytes) -> bool:
    if not owner_key or not data or len(data) > MAX_AVATAR_BYTES:
        return False
    if detect_image_mime(data) is None:
        return False
    AVATAR_DIR.mkdir(parents=True, exist_ok=True)
    _path(owner_key).write_bytes(data)
    return True


def load_avatar(owner_key: str) -> tuple[bytes, str] | None:
    path = _path(owner_key)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    mime = detect_image_mime(data)
    if mime is None:
        return None
    return data, mime


def delete_avatar(owner_key: str) -> bool:
    try:
        _path(owner_key).unlink()
        return True
    except FileNotFoundError:
        return False


def has_avatar(owner_key: str) -> bool:
    return _path(owner_key).exists()


__all__ = [
    "MAX_AVATAR_BYTES",
    "detect_image_mime",
    "save_avatar",
    "load_avatar",
    "delete_avatar",
    "has_avatar",
]
