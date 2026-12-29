"""
Tests for meme_api.py: text rendering, asset listing, and the meme request flow.

S3 and the media catalog are mocked, so no AWS calls are made. Run from the
MemeGeneratorScripts folder:

    python -m unittest -v test_meme_api
"""

import shutil

import httpx
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Tuple
from unittest import mock

from PIL import Image

import os

from sqlalchemy import create_engine, text

# Use a separate Postgres database for tests so real data is never touched.
_PG_SERVER = os.getenv("SOAKINGARRI_TEST_PG_SERVER", "postgresql+psycopg://postgres@localhost:5432")
_TEST_DB = "soakingarri_test"
os.environ["SOAKINGARRI_DATABASE_URL"] = f"{_PG_SERVER}/{_TEST_DB}"


def _ensure_test_database() -> None:
    """
    Create the ``soakingarri_test`` database on the test server if it is missing.

    Connects to the server's ``postgres`` database with autocommit, because
    ``CREATE DATABASE`` cannot run inside a transaction.

    Example:
        >>> _ensure_test_database()  # doctest: +SKIP
        >>> _ensure_test_database()  # second call is a no-op  # doctest: +SKIP
    """
    eng = create_engine(f"{_PG_SERVER}/postgres", isolation_level="AUTOCOMMIT")
    with eng.connect() as conn:
        exists = conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"),
                              {"n": _TEST_DB}).first()
        if not exists:
            conn.execute(text(f'CREATE DATABASE "{_TEST_DB}"'))
    eng.dispose()


_ensure_test_database()

import meme_api  # noqa: E402  (must come after the test database is configured)
from fastapi.testclient import TestClient

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _ffmpeg_has_drawtext() -> bool:
    """
    Check whether the installed ffmpeg includes the ``drawtext`` filter.

    Returns:
        ``True`` if ffmpeg is installed and lists ``drawtext``, otherwise ``False``.

    Example:
        >>> _ffmpeg_has_drawtext() in (True, False)
        True
        >>> HAS_DRAWTEXT == _ffmpeg_has_drawtext()  # doctest: +SKIP
        True
    """
    if not HAS_FFMPEG:
        return False
    out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
    return " drawtext " in out


HAS_DRAWTEXT = _ffmpeg_has_drawtext()


def _make_image(path: Path, size: Tuple[int, int] = (320, 240)) -> Path:
    """
    Write a plain blue test image to ``path``.

    Args:
        path: Where to save the JPEG or PNG.
        size: ``(width, height)`` in pixels. Default 320x240.

    Returns:
        The same ``path``, for chaining.

    Example:
        >>> _make_image(Path("/tmp/a.jpg"))  # doctest: +SKIP
        PosixPath('/tmp/a.jpg')
        >>> _make_image(Path("/tmp/b.png"), size=(640, 480))  # doctest: +SKIP
        PosixPath('/tmp/b.png')
    """
    Image.new("RGB", size, (30, 90, 160)).save(path)
    return path


def _make_video(path: Path, seconds: float = 2.0) -> Path:
    """
    Generate a short test video (test pattern plus a tone) with ffmpeg.

    Args:
        path: Where to write the MP4.
        seconds: Length of the video in seconds. Default 2.0.

    Returns:
        The same ``path``.

    Raises:
        subprocess.CalledProcessError: If ffmpeg fails.

    Example:
        >>> _make_video(Path("/tmp/t.mp4"))  # doctest: +SKIP
        PosixPath('/tmp/t.mp4')
        >>> _make_video(Path("/tmp/t5.mp4"), seconds=5.0)  # doctest: +SKIP
        PosixPath('/tmp/t5.mp4')
    """
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size=320x240:rate=10",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )
    return path


def _probe_size(path: Path) -> str:
    """
    Return the video's ``width,height`` as reported by ffprobe.

    Args:
        path: A video file.

    Returns:
        A string such as ``"320,240"``.

    Raises:
        subprocess.CalledProcessError: If ffprobe fails.

    Example:
        >>> _probe_size(Path("/tmp/t.mp4"))  # doctest: +SKIP
        '320,240'
        >>> _probe_size(Path("/tmp/b.mp4"))  # doctest: +SKIP
        '640,480'
    """
    return subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
        stdout=subprocess.PIPE, text=True, check=True).stdout.strip()


class TestRenderImage(unittest.TestCase):

    def test_keeps_size_and_writes_file(self):
        tmp = Path(tempfile.mkdtemp())
        src = _make_image(tmp / "src.jpg")
        dst = tmp / "out.jpg"
        meme_api.render_image(src, dst, "HELLO MEME", "bottom")
        self.assertTrue(dst.exists())
        with Image.open(dst) as img:
            self.assertEqual(img.size, (320, 240))

    def test_text_changes_pixels(self):
        tmp = Path(tempfile.mkdtemp())
        src = _make_image(tmp / "src.jpg")
        dst = tmp / "out.jpg"
        meme_api.render_image(src, dst, "WORDS", "top")
        with Image.open(src) as a, Image.open(dst) as b:
            self.assertNotEqual(list(a.getdata()), list(b.getdata()))

    def test_long_text_is_wrapped_not_rejected(self):
        tmp = Path(tempfile.mkdtemp())
        src = _make_image(tmp / "src.jpg")
        dst = tmp / "out.jpg"
        meme_api.render_image(src, dst, "word " * 40, "middle")
        self.assertTrue(dst.exists())


@unittest.skipUnless(HAS_DRAWTEXT, "ffmpeg with drawtext not available")
class TestRenderClip(unittest.TestCase):

    def test_clip_keeps_size_and_drops_audio(self):
        if not meme_api.FONT_PATH:
            self.skipTest("no font found")
        tmp = Path(tempfile.mkdtemp())
        src = _make_video(tmp / "src.mp4")
        dst = tmp / "out.mp4"
        meme_api.render_clip(src, dst, "HELLO CLIP", "bottom")
        self.assertEqual(_probe_size(dst), "320,240")
        audio = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
             "stream=codec_type", "-of", "csv=p=0", str(dst)],
            stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
        self.assertEqual(audio, "")

    def test_long_clip_text_stays_inside_frame(self):
        # Regression: long captions used to run past both frame edges
        if not meme_api.FONT_PATH:
            self.skipTest("no font found")
        tmp = Path(tempfile.mkdtemp())
        src = _make_video(tmp / "src.mp4")
        dst = tmp / "out.mp4"
        meme_api.render_clip(src, dst, "WORD " * 60, "bottom")
        self.assertEqual(_probe_size(dst), "320,240")


class TestCaptionFit(unittest.TestCase):

    def test_every_wrapped_line_fits_the_width(self):
        size, font, lines = meme_api.fit_caption("supercalifragilistic " * 12, 320, 240, 20)
        max_width = int(320 * meme_api.CAPTION_MAX_WIDTH_FRACTION) - 2 * max(2, size // 12)
        for line in lines:
            self.assertLessEqual(font.getlength(line), max_width)

    def test_max_length_caption_fits_frame_height(self):
        # The API accepts up to 200 characters; that must stay inside a 240 px frame
        size, font, lines = meme_api.fit_caption("word " * 40, 320, 240, 20)
        self.assertLessEqual(int(size * 1.2) * len(lines), 240)

    def test_short_caption_keeps_base_size(self):
        size, _font, lines = meme_api.fit_caption("HI", 320, 240, 20)
        self.assertEqual((size, lines), (20, ["HI"]))

    def test_newlines_start_new_lines(self):
        _size, _font, lines = meme_api.fit_caption("ONE\nTWO", 320, 240, 20)
        self.assertEqual(lines, ["ONE", "TWO"])


class TestApi(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.image_src = _make_image(self.tmp / "frame.jpg")
        self.catalog = {"version": "1.0", "assets": [
            {"asset_id": "img1", "kind": "image", "tags": {"polarity": ["positive"]},
             "s3_uri": "s3://meme.images/images/frame.jpg", "source_url": "u"},
            {"asset_id": "clip1", "kind": "video", "tags": {"place": ["mall"]},
             "s3_uri": "s3://meme.images/clips/clip.mp4", "source_url": "u"},
            {"asset_id": "local_only", "kind": "image", "tags": {}, "path": "/x.jpg"},
        ]}
        # What the bucket holds: two catalogued files, one uncatalogued file, and a non-media file
        self.bucket_keys = ["images/frame.jpg", "clips/clip.mp4",
                            "images/sg_abc_frame_000.jpg", "images/readme.txt"]
        fake_s3 = mock.Mock()
        fake_s3.get_paginator.return_value.paginate.return_value = [
            {"Contents": [{"Key": k} for k in self.bucket_keys]}]
        meme_api._ASSET_CACHE.update(at=0.0, assets=[])
        patches = [
            mock.patch.object(meme_api.core, "load_media_catalog", return_value=self.catalog),
            mock.patch.object(meme_api, "s3_client", return_value=fake_s3),
            mock.patch.object(meme_api, "presigned_url", return_value="https://signed.example/x"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        # Every API test uses a valid, verified user (the backend check is covered in test_auth.py)
        fake_me = mock.patch.object(meme_api.auth, "fetch_me", return_value=httpx.Response(
            200, json={"id": "u1", "email": "t@example.com", "is_active": True, "is_verified": True}))
        fake_me.start()
        self.addCleanup(fake_me.stop)
        meme_api.auth.clear_cache()
        self.client = TestClient(meme_api.app, headers={"Authorization": "Bearer test-token"})

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

    def test_assets_lists_s3_objects_with_kinds(self):
        r = self.client.get("/assets")
        ids = sorted(a["asset_id"] for a in r.json()["assets"])
        # uncatalogued file gets its name as ID; readme.txt and local-only catalog entries are left out
        self.assertEqual(ids, ["clip1", "img1", "sg_abc_frame_000"])
        kinds = {a["asset_id"]: a["kind"] for a in r.json()["assets"]}
        self.assertEqual(kinds, {"clip1": "clip", "img1": "image", "sg_abc_frame_000": "image"})

    def test_uncatalogued_asset_has_empty_tags_and_is_served(self):
        r = self.client.get("/assets")
        extra = next(a for a in r.json()["assets"] if a["asset_id"] == "sg_abc_frame_000")
        self.assertEqual(extra["tags"], {})
        self.assertEqual(extra["preview_url"], "https://signed.example/x")

    def test_assets_filters_by_kind_and_tag(self):
        self.assertEqual(
            [a["asset_id"] for a in self.client.get("/assets?kind=clip").json()["assets"]],
            ["clip1"])
        self.assertEqual(
            [a["asset_id"] for a in self.client.get("/assets?tag=mall").json()["assets"]],
            ["clip1"])

    def test_bad_kind_is_rejected(self):
        self.assertEqual(self.client.get("/assets?kind=gif").status_code, 400)

    def test_create_meme_validates_input(self):
        r = self.client.post("/memes", json={"asset_id": "img1", "text": ""})
        self.assertEqual(r.status_code, 422)
        r = self.client.post("/memes", json={"asset_id": "img1", "text": "x", "position": "left"})
        self.assertEqual(r.status_code, 422)

    def test_unknown_asset_is_404(self):
        r = self.client.post("/memes", json={"asset_id": "nope", "text": "hi"})
        self.assertEqual(r.status_code, 404)

    def test_full_flow_renders_uploads_and_reports_done(self):
        uploads = []

        def fake_download(bucket, key, filename):
            shutil.copy(self.image_src, filename)

        def fake_upload(filename, bucket, key, ExtraArgs=None):
            uploads.append((bucket, key, ExtraArgs))

        fake_s3 = mock.MagicMock()
        fake_s3.get_paginator.return_value.paginate.return_value = [
            {"Contents": [{"Key": k} for k in self.bucket_keys]}]
        fake_s3.download_file.side_effect = fake_download
        fake_s3.upload_file.side_effect = fake_upload

        with mock.patch.object(meme_api, "s3_client", return_value=fake_s3):
            r = self.client.post("/memes", json={"asset_id": "img1", "text": "HELLO", "position": "top"})
            self.assertEqual(r.status_code, 202)
            meme_id = r.json()["id"]
            status = self.client.get(f"/memes/{meme_id}").json()

        self.assertEqual(status["status"], "done")
        self.assertEqual(status["output_url"], "https://signed.example/x")
        self.assertEqual(len(uploads), 1)
        bucket, key, extra = uploads[0]
        self.assertEqual(bucket, "meme.images")
        self.assertTrue(key.startswith("memes/") and key.endswith(".jpg"))
        self.assertEqual(extra, {"ContentType": "image/jpeg"})

    def test_failed_render_is_reported(self):
        fake_s3 = mock.MagicMock()
        fake_s3.get_paginator.return_value.paginate.return_value = [
            {"Contents": [{"Key": k} for k in self.bucket_keys]}]
        fake_s3.download_file.side_effect = RuntimeError("S3 unreachable")
        with mock.patch.object(meme_api, "s3_client", return_value=fake_s3):
            meme_id = self.client.post("/memes", json={"asset_id": "img1", "text": "x"}).json()["id"]
            status = self.client.get(f"/memes/{meme_id}").json()
        self.assertEqual(status["status"], "failed")
        self.assertIn("S3 unreachable", status["error"])
        self.assertNotIn("output_url", status)

    def test_unknown_meme_is_404(self):
        self.assertEqual(self.client.get("/memes/doesnotexist").status_code, 404)

    def test_download_unknown_meme_is_404(self):
        r = self.client.get("/memes/doesnotexist/download", follow_redirects=False)
        self.assertEqual(r.status_code, 404)

    def test_download_not_ready_is_409(self):
        meme_api.db.execute("DELETE FROM memes WHERE id = 'dl_busy'")
        meme_api.db.execute("INSERT INTO memes (id, asset_id, text, position, status, created_at) "
                   "VALUES ('dl_busy', 'img1', 'HI', 'top', 'rendering', 0)")
        r = self.client.get("/memes/dl_busy/download", follow_redirects=False)
        self.assertEqual(r.status_code, 409)

    def test_download_done_redirects_to_attachment_link(self):
        meme_api.db.execute("DELETE FROM memes WHERE id = 'dl_done'")
        meme_api.db.execute("INSERT INTO memes (id, asset_id, text, position, status, output_key, created_at) "
                   "VALUES ('dl_done', 'img1', 'HI', 'top', 'done', 'memes/dl_done.jpg', 0)")
        fake_s3 = mock.MagicMock()
        fake_s3.get_paginator.return_value.paginate.return_value = [
            {"Contents": [{"Key": k} for k in self.bucket_keys]}]
        fake_s3.generate_presigned_url.return_value = "https://signed.example/dl"
        with mock.patch.object(meme_api, "s3_client", return_value=fake_s3):
            r = self.client.get("/memes/dl_done/download", follow_redirects=False)
        self.assertEqual(r.status_code, 302)
        self.assertEqual(r.headers["location"], "https://signed.example/dl")
        params = fake_s3.generate_presigned_url.call_args.kwargs["Params"]
        self.assertEqual(params["Key"], "memes/dl_done.jpg")
        self.assertEqual(params["ResponseContentDisposition"],
                         'attachment; filename="soakingarri-meme-dl_done.jpg"')

    def test_output_url_is_a_download_link(self):
        meme_api.db.execute("DELETE FROM memes WHERE id = 'dl_link'")
        meme_api.db.execute("INSERT INTO memes (id, asset_id, text, position, status, output_key, created_at) "
                   "VALUES ('dl_link', 'img1', 'HI', 'top', 'done', 'memes/dl_link.jpg', 0)")
        with mock.patch.object(meme_api, "presigned_url", return_value="https://signed.example/link") as signer:
            body = self.client.get("/memes/dl_link").json()
        self.assertEqual(body["output_url"], "https://signed.example/link")
        self.assertEqual(body["view_url"], "https://signed.example/link")
        signer.assert_any_call("memes/dl_link.jpg", download_name="soakingarri-meme-dl_link.jpg")
        signer.assert_any_call("memes/dl_link.jpg")

