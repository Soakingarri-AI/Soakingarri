"""
Tests for auth.py: backend token checks and the protected meme routes.

The backend's ``/auth/me`` endpoint is mocked, so no network calls are made.

Run from the MemeGeneratorScripts folder:

    python -m unittest -v test_auth
"""

import os
import unittest
from typing import Any, Dict, Optional
from unittest import mock

import httpx

# Use the test database before meme_api is imported (same setup as test_meme_api)
_PG_SERVER = os.getenv("SOAKINGARRI_TEST_PG_SERVER", "postgresql+psycopg://postgres@localhost:5432")
os.environ["SOAKINGARRI_DATABASE_URL"] = f"{_PG_SERVER}/soakingarri_test"

import auth  # noqa: E402
import meme_api  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def me_response(status: int = 200, **overrides: Any) -> httpx.Response:
    """
    Build a fake backend response for ``GET /auth/me``.

    Args:
        status: HTTP status code to return. Default 200.
        **overrides: Fields to change in the user body, such as ``is_active=False``.

    Returns:
        An ``httpx.Response`` with a JSON user body.

    Example:
        >>> me_response().status_code
        200
        >>> me_response(is_verified=False).json()["is_verified"]
        False
    """
    user: Dict[str, Any] = {
        "id": "11111111-2222-3333-4444-555555555555",
        "email": "tester@example.com",
        "full_name": "Test User",
        "is_active": True,
        "is_verified": True,
        "created_at": "2026-01-01T00:00:00Z",
    }
    user.update(overrides)
    return httpx.Response(status, json=user)


class TestCheckToken(unittest.TestCase):

    def setUp(self):
        auth.clear_cache()
        self.addCleanup(auth.clear_cache)

    def test_valid_active_verified_user_is_accepted(self):
        with mock.patch.object(auth, "fetch_me", return_value=me_response()):
            user = auth.check_token("good-token")
        self.assertEqual(user["email"], "tester@example.com")

    def test_backend_rejection_gives_401(self):
        with mock.patch.object(auth, "fetch_me", return_value=me_response(401)):
            with self.assertRaises(HTTPException) as ctx:
                auth.check_token("bad-token")
        self.assertEqual(ctx.exception.status_code, 401)

    def test_inactive_account_gives_403(self):
        with mock.patch.object(auth, "fetch_me", return_value=me_response(is_active=False)):
            with self.assertRaises(HTTPException) as ctx:
                auth.check_token("token")
        self.assertEqual(ctx.exception.status_code, 403)

    def test_unverified_email_gives_403(self):
        with mock.patch.object(auth, "fetch_me", return_value=me_response(is_verified=False)):
            with self.assertRaises(HTTPException) as ctx:
                auth.check_token("token")
        self.assertEqual(ctx.exception.status_code, 403)

    def test_backend_unreachable_gives_503(self):
        with mock.patch.object(auth, "fetch_me", side_effect=httpx.ConnectError("down")):
            with self.assertRaises(HTTPException) as ctx:
                auth.check_token("token")
        self.assertEqual(ctx.exception.status_code, 503)

    def test_backend_server_error_gives_503(self):
        with mock.patch.object(auth, "fetch_me", return_value=me_response(500)):
            with self.assertRaises(HTTPException) as ctx:
                auth.check_token("token")
        self.assertEqual(ctx.exception.status_code, 503)

    def test_valid_result_is_cached(self):
        with mock.patch.object(auth, "fetch_me", return_value=me_response()) as fake:
            auth.check_token("token")
            auth.check_token("token")
        self.assertEqual(fake.call_count, 1)

    def test_rejected_result_is_not_cached(self):
        with mock.patch.object(auth, "fetch_me", return_value=me_response(is_active=False)) as fake:
            for _ in range(2):
                with self.assertRaises(HTTPException):
                    auth.check_token("token")
        self.assertEqual(fake.call_count, 2)


class FakeRequest:
    """Stand-in for a FastAPI request, with only the cookies that require_user reads."""

    def __init__(self, cookies: Optional[Dict[str, str]] = None):
        self.cookies = cookies or {}


class TestRequireUser(unittest.TestCase):

    def setUp(self):
        auth.clear_cache()
        self.addCleanup(auth.clear_cache)

    def test_missing_header_gives_401(self):
        with self.assertRaises(HTTPException) as ctx:
            auth.require_user(FakeRequest(), None)
        self.assertEqual(ctx.exception.status_code, 401)

    def test_non_bearer_header_gives_401(self):
        with self.assertRaises(HTTPException) as ctx:
            auth.require_user(FakeRequest(), "Basic abc")
        self.assertEqual(ctx.exception.status_code, 401)

    def test_empty_bearer_gives_401(self):
        with self.assertRaises(HTTPException) as ctx:
            auth.require_user(FakeRequest(), "Bearer   ")
        self.assertEqual(ctx.exception.status_code, 401)

    def test_cookie_token_is_used_when_no_header(self):
        with mock.patch.object(auth, "fetch_me", return_value=me_response()) as fake:
            auth.require_user(FakeRequest({"access_token": "cookie-token"}), None)
        fake.assert_called_once_with("cookie-token")

    def test_header_takes_priority_over_cookie(self):
        with mock.patch.object(auth, "fetch_me", return_value=me_response()) as fake:
            auth.require_user(FakeRequest({"access_token": "cookie-token"}), "Bearer header-token")
        fake.assert_called_once_with("header-token")

    def test_bearer_token_is_forwarded_to_backend(self):
        with mock.patch.object(auth, "fetch_me", return_value=me_response()) as fake:
            auth.require_user(FakeRequest(), "Bearer abc123")
        fake.assert_called_once_with("abc123")


class TestProtectedRoutes(unittest.TestCase):

    def setUp(self):
        auth.clear_cache()
        self.addCleanup(auth.clear_cache)
        catalog = {"version": "1.0", "assets": [
            {"asset_id": "img1", "kind": "image", "tags": {},
             "s3_uri": "s3://meme.images/images/frame.jpg", "source_url": "u"},
        ]}
        for patch in (
            mock.patch.object(meme_api.core, "load_media_catalog", return_value=catalog),
            mock.patch.object(meme_api, "presigned_url", return_value="https://signed.example/x"),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.client = TestClient(meme_api.app)

    def test_health_is_public(self):
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_assets_requires_a_token(self):
        self.assertEqual(self.client.get("/assets").status_code, 401)

    def test_create_meme_requires_a_token(self):
        r = self.client.post("/memes", json={"asset_id": "img1", "text": "hi"})
        self.assertEqual(r.status_code, 401)

    def test_get_meme_requires_a_token(self):
        self.assertEqual(self.client.get("/memes/anything").status_code, 401)

    def test_rejected_token_is_refused_on_assets(self):
        with mock.patch.object(auth, "fetch_me", return_value=me_response(401)):
            r = self.client.get("/assets", headers={"Authorization": "Bearer bad"})
        self.assertEqual(r.status_code, 401)

    def test_unverified_user_is_refused_on_assets(self):
        with mock.patch.object(auth, "fetch_me", return_value=me_response(is_verified=False)):
            r = self.client.get("/assets", headers={"Authorization": "Bearer ok"})
        self.assertEqual(r.status_code, 403)

    def test_valid_user_gets_assets(self):
        with mock.patch.object(auth, "fetch_me", return_value=me_response()):
            r = self.client.get("/assets", headers={"Authorization": "Bearer ok"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["count"], 1)


class TestCookieSignIn(unittest.TestCase):

    def setUp(self):
        auth.clear_cache()
        self.addCleanup(auth.clear_cache)
        catalog = {"version": "1.0", "assets": []}
        patch = mock.patch.object(meme_api.core, "load_media_catalog", return_value=catalog)
        patch.start()
        self.addCleanup(patch.stop)
        self.client = TestClient(meme_api.app)

    def test_cookie_alone_gives_access(self):
        self.client.cookies.set("access_token", "cookie-token")
        with mock.patch.object(auth, "fetch_me", return_value=me_response()):
            r = self.client.get("/assets")
        self.assertEqual(r.status_code, 200)

    def test_no_cookie_or_header_gives_401(self):
        self.assertEqual(self.client.get("/assets").status_code, 401)


if __name__ == "__main__":
    unittest.main(verbosity=2)
