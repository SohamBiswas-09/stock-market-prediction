from __future__ import annotations

from fastapi.testclient import TestClient

from backend.database import init_db
from backend.main import app


def test_health_and_jwt_auth_flow():
    init_db()
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        # Unauthorized history must fail with 401
        r_unauth = client.get("/api/history")
        assert r_unauth.status_code == 401

        # Register & login flow (using unique test username)
        import uuid

        uname = f"mtech_{uuid.uuid4().hex[:8]}"
        r_reg = client.post("/auth/register", json={"username": uname, "password": "strongpassword123"})
        assert r_reg.status_code == 201
        token = r_reg.json()["access_token"]
        assert token

        # Login with wrong password fails
        r_bad = client.post("/auth/login", json={"username": uname, "password": "wrongpassword"})
        assert r_bad.status_code == 401

        # Login with correct password succeeds
        r_ok = client.post("/auth/login", json={"username": uname, "password": "strongpassword123"})
        assert r_ok.status_code == 200

        # Authorized history succeeds
        r_hist = client.get("/api/history", headers={"Authorization": f"Bearer {token}"})
        assert r_hist.status_code == 200
        assert r_hist.json()["username"] == uname
