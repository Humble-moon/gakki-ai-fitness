"""个人资料接口：昵称与头像。用替身存储，不依赖 PostgreSQL。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch):
    from app import server

    # 身份解析在其它测试里已覆盖，这里固定成一个合法归属键。
    monkeypatch.setattr(server, "_profile_owner", lambda principal, key: "g1_test")
    return TestClient(server.app)


@pytest.fixture
def avatar_dir(tmp_path, monkeypatch):
    from src.storage import avatar_store

    target = tmp_path / "avatars"
    monkeypatch.setattr(avatar_store, "AVATAR_DIR", target)
    return target


def test_profile_roundtrip(client, monkeypatch):
    from app import server

    saved = {"name": ""}

    class FakeMemory:
        def get_preferences(self, owner):
            return {"display_name": saved["name"]}

        def save_preference(self, owner, key, value):
            saved["name"] = value

    monkeypatch.setattr(server.orch, "long_term", FakeMemory())

    first = client.get("/api/profile", params={"athlete_key": "g1_test"})
    assert first.status_code == 200
    assert first.json()["display_name"] == ""

    patched = client.patch("/api/profile", params={"athlete_key": "g1_test"},
                           json={"display_name": "  铁人  "})
    assert patched.status_code == 200
    assert patched.json()["display_name"] == "铁人"

    second = client.get("/api/profile", params={"athlete_key": "g1_test"})
    assert second.json()["display_name"] == "铁人"


def test_avatar_upload_read_and_delete(client, avatar_dir):
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    upload = client.post("/api/profile/avatar", params={"athlete_key": "g1_test"},
                         files={"file": ("a.png", png, "image/png")})
    assert upload.status_code == 200

    fetched = client.get("/api/profile/avatar", params={"athlete_key": "g1_test"})
    assert fetched.status_code == 200
    assert fetched.headers["content-type"].startswith("image/png")

    removed = client.delete("/api/profile/avatar", params={"athlete_key": "g1_test"})
    assert removed.json()["removed"] is True
    assert client.get("/api/profile/avatar",
                      params={"athlete_key": "g1_test"}).status_code == 404


def test_avatar_rejects_non_image(client, avatar_dir):
    upload = client.post(
        "/api/profile/avatar", params={"athlete_key": "g1_test"},
        files={"file": ("a.txt", b"hello", "text/plain")})
    assert upload.status_code == 400
    assert upload.json()["error"]["code"] == "AVATAR_INVALID"


def test_avatar_rejects_oversized_file(client, avatar_dir):
    from src.storage.avatar_store import MAX_AVATAR_BYTES

    big = b"\x89PNG\r\n\x1a\n" + b"\x00" * (MAX_AVATAR_BYTES + 10)
    upload = client.post(
        "/api/profile/avatar", params={"athlete_key": "g1_test"},
        files={"file": ("big.png", big, "image/png")})
    assert upload.status_code == 413
