"""
FastAPI routes, text rendering, and S3 access for the SoakinGarri meme generator.

This module sits next to ``meme_generator-1.0.py`` and reuses its media catalog
helper. Database access goes through ``db.py`` (Postgres). It does not change
the generator file.

Flow:
    1. GET  /assets           list image and clip assets (presigned preview URLs)
    2. POST /memes            queue a meme: pick an asset, add text, choose position
    3. GET  /memes/{id}       status, and a presigned download URL once it is done

A background task downloads the source from S3, draws the text (Pillow for
images, ffmpeg drawtext for clips), and uploads the result under
``SOAKINGARRI_MEME_PREFIX`` (default ``memes/``) in ``SOAKINGARRI_S3_BUCKET``.

Configuration (environment variables):
    SOAKINGARRI_S3_BUCKET     default: meme.images
    SOAKINGARRI_S3_REGION     default: us-east-2
    SOAKINGARRI_MEME_PREFIX   default: memes/
    SOAKINGARRI_FONT_PATH     optional path to a .ttf font
    SOAKINGARRI_DATABASE_URL  Postgres connection string (see db.py)

Run:
    uvicorn meme_api:app --reload

Example:
    curl "http://127.0.0.1:8000/assets?kind=clip"
    curl -X POST http://127.0.0.1:8000/memes -H "Content-Type: application/json" \\
         -d '{"asset_id": "<id>", "text": "hello", "position": "bottom"}'
"""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Literal, Optional, Tuple

import boto3
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import db  # Postgres access, see db.py  # noqa: E402
import auth  # backend token checks, see auth.py  # noqa: E402

# ---------------------------------------------------------------------------
# Reuse the existing generator module (its file name has a hyphen, so load by path)
# ---------------------------------------------------------------------------
_HERE: Path = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("meme_core", _HERE / "meme_generator-1.0.py")
core: ModuleType = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
S3_BUCKET: str = os.getenv("SOAKINGARRI_S3_BUCKET", "meme.images").strip()
S3_REGION: str = os.getenv("SOAKINGARRI_S3_REGION", "us-east-2").strip()
MEME_PREFIX: str = os.getenv("SOAKINGARRI_MEME_PREFIX", "memes/").strip().strip("/") + "/"

# Where the extractor uploads files, and the extensions the API serves from them
S3_IMAGE_PREFIX: str = "images/"
S3_CLIP_PREFIX: str = "clips/"
IMAGE_EXTS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
CLIP_EXTS: Tuple[str, ...] = (".mp4", ".webm", ".mov")
ASSET_CACHE_SECONDS: int = 60
_ASSET_CACHE: Dict[str, Any] = {"at": 0.0, "assets": []}

_FONT_CANDIDATES: List[str] = [
    os.getenv("SOAKINGARRI_FONT_PATH", ""),
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",                 # macOS
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",              # Linux
]
FONT_PATH: Optional[str] = next((p for p in _FONT_CANDIDATES if p and os.path.exists(p)), None)

POSITIONS: Tuple[str, ...] = ("top", "middle", "bottom")
KINDS: Dict[str, str] = {"image": "image", "clip": "video"}  # API name -> catalog kind

app: FastAPI = FastAPI(title="SoakinGarri Meme API")


# ---------------------------------------------------------------------------
# Database: a memes table next to the generator's tables
# ---------------------------------------------------------------------------
def init_db() -> None:
    """
    Create the ``memes`` table if it does not exist.

    Columns: id, asset_id, text, position, status, output_key, error, created_at.
    Safe to call on every start-up.

    Example:
        >>> init_db()  # doctest: +SKIP
        >>> db.fetch_one("SELECT to_regclass('memes') IS NOT NULL AS ok")  # doctest: +SKIP
        {'ok': True}
    """
    db.execute("""
        CREATE TABLE IF NOT EXISTS memes (
            id TEXT PRIMARY KEY,
            asset_id TEXT NOT NULL,
            text TEXT NOT NULL,
            position TEXT NOT NULL,
            status TEXT NOT NULL,
            output_key TEXT,
            error TEXT,
            created_at BIGINT NOT NULL
        )
    """)


def _set_status(meme_id: str, status: str, output_key: Optional[str] = None,
                error: Optional[str] = None) -> None:
    """
    Update a meme's status, and optionally its output key or error message.

    ``output_key`` keeps its old value when ``None`` is passed, so a failure
    does not erase a previous key.

    Args:
        meme_id: The meme's ``id``.
        status: New status: ``queued``, ``rendering``, ``done`` or ``failed``.
        output_key: S3 key of the finished file, or ``None`` to leave it unchanged.
        error: Error message for a failed render, or ``None``.

    Example:
        >>> _set_status("abc123", "rendering")  # doctest: +SKIP
        >>> _set_status("abc123", "done", output_key="memes/abc123.jpg")  # doctest: +SKIP
    """
    db.execute(
        "UPDATE memes SET status = :status, output_key = COALESCE(:output_key, output_key), "
        "error = :error WHERE id = :id",
        {"status": status, "output_key": output_key, "error": error, "id": meme_id},
    )


init_db()


# ---------------------------------------------------------------------------
# S3 access
# ---------------------------------------------------------------------------
def s3_client() -> Any:
    """
    Create a boto3 S3 client for ``S3_REGION``.

    Credentials come from the standard boto3 chain (``~/.aws/credentials``,
    environment variables, or an IAM role).

    Returns:
        A boto3 S3 client.

    Example:
        >>> client = s3_client()  # doctest: +SKIP
        >>> client.meta.region_name  # doctest: +SKIP
        'us-east-2'
    """
    return boto3.client("s3", region_name=S3_REGION)


def presigned_url(key: str, expires: int = 3600, download_name: Optional[str] = None) -> str:
    """
    Return a short-lived download link for an object in ``S3_BUCKET``.

    The bucket itself stays private. Only holders of the link can fetch the file.

    Args:
        key: The S3 object key, for example ``memes/abc123.jpg``.
        expires: Seconds until the link stops working. Default 3600 (one hour).

    Returns:
        A signed HTTPS URL.

    Example:
        >>> presigned_url("memes/abc123.jpg")  # doctest: +SKIP
        'https://meme.images.s3.us-east-2.amazonaws.com/memes/abc123.jpg?X-Amz-...'
        >>> presigned_url("clips/clip.mp4", expires=600)  # doctest: +SKIP
        'https://meme.images.s3.us-east-2.amazonaws.com/clips/clip.mp4?X-Amz-...'
    """
    params: Dict[str, Any] = {"Bucket": S3_BUCKET, "Key": key}
    if download_name:
        # Makes a plain link save the file instead of opening it; needs no sign-in or CORS
        params["ResponseContentDisposition"] = f'attachment; filename="{download_name}"'
    return s3_client().generate_presigned_url("get_object", Params=params, ExpiresIn=expires)


def split_s3_uri(uri: str) -> Tuple[str, str]:
    """
    Split an ``s3://bucket/key`` URI into its bucket and key.

    Args:
        uri: A URI starting with ``s3://``.

    Returns:
        A ``(bucket, key)`` tuple of strings.

    Raises:
        ValueError: If ``uri`` does not start with ``s3://``.

    Example:
        >>> split_s3_uri("s3://meme.images/clips/clip.mp4")
        ('meme.images', 'clips/clip.mp4')
        >>> split_s3_uri("https://example.com/x.jpg")  # doctest: +SKIP
        Traceback (most recent call last):
        ValueError: Not an S3 URI: https://example.com/x.jpg
    """
    if not uri.startswith("s3://"):
        raise ValueError(f"Not an S3 URI: {uri}")
    bucket, key = uri[5:].split("/", 1)
    return bucket, key


# ---------------------------------------------------------------------------
# Assets (listed directly from S3; the media catalog adds IDs and tags)
# ---------------------------------------------------------------------------
def _catalog_by_s3_key() -> Dict[str, Dict[str, Any]]:
    """
    Map each S3 key to its media-catalog entry, for metadata only.

    The catalog supplies ``asset_id``, ``tags`` and ``source_url`` so existing
    IDs and tag filters keep working. A missing or unreadable catalog gives an
    empty map, and assets are still listed from S3.

    Returns:
        A dictionary of ``{s3_key: catalog_entry}``.

    Example:
        >>> _catalog_by_s3_key()  # doctest: +SKIP
        {'images/frame.jpg': {'asset_id': 'img1', 'tags': {...}, ...}}
    """
    try:
        catalog: Dict[str, Any] = core.load_media_catalog()
    except Exception:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for a in catalog.get("assets", []):
        uri = a.get("s3_uri")
        if not uri:
            continue
        try:
            _bucket, key = split_s3_uri(uri)
        except ValueError:
            continue
        out[key] = a
    return out


def _s3_assets(force: bool = False) -> List[Dict[str, Any]]:
    """
    Return every image and clip in the S3 bucket, listed directly from S3.

    The result is cached for ``ASSET_CACHE_SECONDS``. Pass ``force=True`` to
    refresh it now.

    Returns:
        A list of asset dictionaries with ``asset_id``, ``kind``, ``tags``,
        ``source_url`` and ``s3_uri``.

    Example:
        >>> _s3_assets()  # doctest: +SKIP
        [{'asset_id': 'img1', 'kind': 'image', 'tags': {...}, 's3_uri': 's3://meme.images/images/frame.jpg'}]
    """
    now = time.time()
    if not force and now - _ASSET_CACHE["at"] < ASSET_CACHE_SECONDS:
        return _ASSET_CACHE["assets"]

    meta = _catalog_by_s3_key()
    client = s3_client()
    paginator = client.get_paginator("list_objects_v2")
    assets: List[Dict[str, Any]] = []
    for prefix, kind, exts in ((S3_IMAGE_PREFIX, "image", IMAGE_EXTS),
                               (S3_CLIP_PREFIX, "video", CLIP_EXTS)):
        for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if not key.lower().endswith(exts):
                    continue
                entry = meta.get(key, {})
                assets.append({
                    "asset_id": entry.get("asset_id") or Path(key).stem,
                    "kind": kind,
                    "tags": entry.get("tags", {}),
                    "source_url": entry.get("source_url"),
                    "s3_uri": f"s3://{S3_BUCKET}/{key}",
                })
    _ASSET_CACHE.update(at=now, assets=assets)
    return assets


def _find_asset(asset_id: str) -> Dict[str, Any]:
    """
    Look up one S3-backed asset by its ``asset_id``.

    Args:
        asset_id: The asset's ID (from the catalog, or the S3 file name).

    Returns:
        The asset dictionary.

    Raises:
        HTTPException: 404 if no S3-backed asset has that ID.

    Example:
        >>> _find_asset("clip-001")  # doctest: +SKIP
        {'asset_id': 'clip-001', 'kind': 'video', 's3_uri': 's3://meme.images/clips/...'}
        >>> _find_asset("missing")  # doctest: +SKIP
        Traceback (most recent call last):
        HTTPException: 404
    """
    for a in _s3_assets():
        if a.get("asset_id") == asset_id:
            return a
    raise HTTPException(status_code=404, detail=f"Asset not found: {asset_id}")


def _public_asset(a: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert a catalog asset into the shape the API returns.

    The API name for ``video`` is ``clip``, and ``image`` stays ``image``.
    A presigned preview link is added.

    Args:
        a: A catalog asset with an ``s3_uri``.

    Returns:
        A dictionary with ``asset_id``, ``kind``, ``tags``, ``source_url`` and ``preview_url``.

    Example:
        >>> _public_asset({"asset_id": "c1", "kind": "video", "tags": {},
        ...                "s3_uri": "s3://meme.images/clips/c1.mp4"})  # doctest: +SKIP
        {'asset_id': 'c1', 'kind': 'clip', 'tags': {}, 'source_url': None, 'preview_url': 'https://...'}
        >>> _public_asset({"asset_id": "i1", "kind": "image", "tags": {"polarity": ["positive"]},
        ...                "s3_uri": "s3://meme.images/images/i1.jpg"})["kind"]  # doctest: +SKIP
        'image'
    """
    bucket, key = split_s3_uri(a["s3_uri"])
    api_kind = "clip" if a.get("kind") == "video" else "image"
    return {
        "asset_id": a.get("asset_id"),
        "kind": api_kind,
        "tags": a.get("tags", {}),
        "source_url": a.get("source_url"),
        "preview_url": presigned_url(key),
    }


# ---------------------------------------------------------------------------
# Text rendering
# ---------------------------------------------------------------------------
CAPTION_MAX_WIDTH_FRACTION: float = 0.9   # a line may use at most 90% of the frame width
CAPTION_MAX_BLOCK_FRACTION: float = 0.4   # the whole caption block may use at most 40% of the height
MIN_CAPTION_SIZE: int = 16


def _load_font(size: int) -> Any:
    return ImageFont.truetype(FONT_PATH, size) if FONT_PATH else ImageFont.load_default()


def wrap_to_width(text: str, font: Any, max_width: int) -> List[str]:
    """
    Split ``text`` into lines that each fit within ``max_width`` pixels when drawn
    with ``font``. Words are measured with the real font, not estimated by length.
    A single word wider than ``max_width`` is split across lines by character.
    Newlines in ``text`` start a new line.
    """
    lines: List[str] = []
    for paragraph in text.split("\n"):
        cur = ""
        for word in paragraph.split():
            while font.getlength(word) > max_width and len(word) > 1:
                cut = len(word)
                while cut > 1 and font.getlength(word[:cut]) > max_width:
                    cut -= 1
                if cur:
                    lines.append(cur)
                    cur = ""
                lines.append(word[:cut])
                word = word[cut:]
            candidate = f"{cur} {word}" if cur else word
            if font.getlength(candidate) <= max_width:
                cur = candidate
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


def fit_caption(text: str, width: int, height: int, base_size: int) -> Tuple[int, Any, List[str]]:
    """
    Choose a font size and line wrapping so the caption fits the frame.

    Starts at ``base_size`` and shrinks by 4 px until the caption block is at most
    ``CAPTION_MAX_BLOCK_FRACTION`` of the frame height, or the minimum size is reached.

    Returns:
        (font size, font, lines)
    """
    size = base_size
    while True:
        font = _load_font(size)
        stroke = max(2, size // 12)
        max_width = int(width * CAPTION_MAX_WIDTH_FRACTION) - 2 * stroke
        lines = wrap_to_width(text, font, max_width)
        block_h = int(size * 1.2) * len(lines)
        if block_h <= height * CAPTION_MAX_BLOCK_FRACTION or size <= MIN_CAPTION_SIZE:
            return size, font, lines
        size = max(MIN_CAPTION_SIZE, size - 4)


def probe_size(src: Path) -> Tuple[int, int]:
    """Return the (width, height) of the first video stream in ``src``, using ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(src)],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    w, h = out.split(",")[:2]
    return int(w), int(h)


def render_image(src: Path, dst: Path, text: str, position: str = "bottom") -> None:
    """
    Draw ``text`` onto a still image with a black outline, then save it to ``dst``.

    Long text is wrapped to fit the image width. The font size is one twelfth of
    the image height (minimum 16 px). If no font file is found, Pillow's default
    font is used. The output is saved as JPEG at quality 95.

    Args:
        src: Path to the source image.
        dst: Path for the rendered image. Its suffix is not used to choose the format.
        text: The text to draw.
        position: Where to place the text: ``"top"``, ``"middle"`` or ``"bottom"``.

    Returns:
        None. The result is written to ``dst``.

    Example:
        >>> render_image(Path("frame.jpg"), Path("meme.jpg"), "HELLO", "top")  # doctest: +SKIP
        >>> render_image(Path("frame.jpg"), Path("meme2.jpg"), "a longer caption", "bottom")  # doctest: +SKIP
    """
    img = Image.open(src).convert("RGB")
    draw = ImageDraw.Draw(img)
    size, font, lines = fit_caption(text, img.width, img.height, max(16, img.height // 12))
    stroke = max(2, size // 12)
    line_h = int(size * 1.2)
    block_h = line_h * len(lines)

    if position == "top":
        y = 20
    elif position == "middle":
        y = (img.height - block_h) // 2
    else:
        y = img.height - block_h - 30

    for line in lines:
        w = draw.textbbox((0, 0), line, font=font, stroke_width=stroke)[2]
        x = (img.width - w) // 2
        draw.text((x, y), line, font=font, fill="#F59E0B",
                  stroke_width=stroke, stroke_fill="black")
        y += line_h
    img.save(dst, quality=95)


def render_clip(src: Path, dst: Path, text: str, position: str = "bottom") -> None:
    """
    Draw ``text`` onto a video with ffmpeg ``drawtext``. The output has no audio track.

    The text is written to a temporary file first, so quotes and colons in the
    text cannot break the ffmpeg filter. The video is re-encoded, and audio is
    dropped (``-an``).

    Args:
        src: Path to the source video.
        dst: Path for the rendered video (MP4 recommended).
        text: The text to draw.
        position: Where to place the text: ``"top"``, ``"middle"`` or ``"bottom"``.

    Returns:
        None. The result is written to ``dst``.

    Raises:
        RuntimeError: If no font file is available.
        subprocess.CalledProcessError: If ffmpeg fails.

    Example:
        >>> render_clip(Path("clip.mp4"), Path("meme.mp4"), "HELLO CLIP", "bottom")  # doctest: +SKIP
        >>> render_clip(Path("clip.mp4"), Path("top.mp4"), "it's: a \\"test\\"", "top")  # doctest: +SKIP
    """
    if not FONT_PATH:
        raise RuntimeError("No font found. Set SOAKINGARRI_FONT_PATH to a .ttf file.")
    # ffmpeg drawtext does not wrap, so wrap here (measured with the real font) to the frame width
    width, height = probe_size(src)
    size, _font, lines = fit_caption(text, width, height, max(16, height // 12))
    wrapped = "\n".join(lines)
    line_spacing = max(2, int(size * 0.2))
    # Write the text to a file so quotes and colons never break the filter syntax
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(wrapped)
        text_file: str = f.name
    try:
        y = {"top": "20", "middle": "(h-text_h)/2"}.get(position, "h-text_h-30")
        vf = (
            f"drawtext=textfile='{text_file}':fontfile='{FONT_PATH}'"
            f":fontsize={size}:line_spacing={line_spacing}"
            f":fontcolor=0xF59E0B:borderw=3:bordercolor=black"
            f":x=(w-text_w)/2:y={y}"
        )
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(src), "-vf", vf, "-an",
             "-c:v", "libx264", "-preset", "ultrafast", str(dst)],
            check=True,
        )
    finally:
        Path(text_file).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------
def _process_meme(meme_id: str, asset_id: str, text: str, position: str) -> None:
    """
    Render one meme in the background and record the outcome.

    Steps: mark ``rendering``, download the source from S3 into a temporary folder,
    render the text, upload the result under ``MEME_PREFIX``, mark ``done``. Any
    exception marks the meme ``failed`` with the error message. The temporary
    folder is always removed.

    Args:
        meme_id: The meme's ``id``.
        asset_id: The source asset's ``asset_id``.
        text: The text to draw.
        position: ``"top"``, ``"middle"`` or ``"bottom"``.

    Returns:
        None. Results are stored in the ``memes`` table.

    Example:
        >>> _process_meme("abc123", "img-001", "HELLO", "bottom")  # doctest: +SKIP
        >>> _process_meme("abc124", "clip-002", "LONG CLIP TEXT", "top")  # doctest: +SKIP
    """
    _set_status(meme_id, "rendering")
    work = Path(tempfile.mkdtemp(prefix="meme_"))
    try:
        asset = _find_asset(asset_id)
        bucket, key = split_s3_uri(asset["s3_uri"])
        src = work / Path(key).name
        s3_client().download_file(bucket, key, str(src))

        is_video = asset.get("kind") == "video"
        ext = src.suffix.lower() if src.suffix else (".mp4" if is_video else ".jpg")
        dst = work / f"{meme_id}{ext}"
        if is_video:
            render_clip(src, dst, text, position)
        else:
            render_image(src, dst, text, position)

        output_key = f"{MEME_PREFIX}{meme_id}{ext}"
        content_type = "video/mp4" if is_video else "image/jpeg"
        s3_client().upload_file(str(dst), S3_BUCKET, output_key,
                                ExtraArgs={"ContentType": content_type})
        _set_status(meme_id, "done", output_key=output_key)
    except Exception as e:  # record the failure so the client can see it
        _set_status(meme_id, "failed", error=str(e)[-500:])
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------
class MemeRequest(BaseModel):
    """
    Request body for ``POST /memes``.

    Attributes:
        asset_id: ID of the asset to use, from ``GET /assets``.
        text: Caption text, 1 to 200 characters.
        position: Where to place the caption: ``"top"``, ``"middle"`` or ``"bottom"``.

    Example:
        >>> MemeRequest(asset_id="img-001", text="HELLO")  # doctest: +SKIP
        MemeRequest(asset_id='img-001', text='HELLO', position='bottom')
        >>> MemeRequest(asset_id="img-001", text="top text", position="top")  # doctest: +SKIP
        MemeRequest(asset_id='img-001', text='top text', position='top')
    """

    asset_id: str
    text: str = Field(min_length=1, max_length=200)
    position: Literal["top", "middle", "bottom"] = "bottom"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> Dict[str, Any]:
    """
    Report that the API is running, with its bucket and font settings.

    Returns:
        A dictionary with ``status``, ``bucket`` and ``font``.

    Example:
        >>> health()  # doctest: +SKIP
        {'status': 'ok', 'bucket': 'meme.images', 'font': '/System/Library/.../Arial Bold.ttf'}
        >>> health()["status"]  # doctest: +SKIP
        'ok'
    """
    return {"status": "ok", "bucket": S3_BUCKET, "font": FONT_PATH}


@app.get("/assets")
def list_assets(kind: Optional[str] = Query(None, description="image or clip"),
                tag: Optional[str] = Query(None, description="match any tag value"),
                user: Dict[str, Any] = Depends(auth.require_user)) -> Dict[str, Any]:
    """
    List S3-backed assets, optionally filtered by kind and tag.

    Args:
        kind: ``"image"`` or ``"clip"``. ``None`` returns both.
        tag: A tag value to match against any tag key. ``None`` disables the filter.

    Returns:
        A dictionary with ``count`` and ``assets``.

    Raises:
        HTTPException: 400 if ``kind`` is not ``"image"`` or ``"clip"``.

    Example:
        >>> list_assets(kind="clip")  # doctest: +SKIP
        {'count': 3, 'assets': [{'asset_id': 'clip-001', 'kind': 'clip', ...}, ...]}
        >>> list_assets(tag="mall")  # doctest: +SKIP
        {'count': 1, 'assets': [{'asset_id': 'clip-001', 'kind': 'clip', 'tags': {'place': ['mall']}, ...}]}
    """
    if kind is not None and kind not in KINDS:
        raise HTTPException(status_code=400, detail="kind must be 'image' or 'clip'")
    out: List[Dict[str, Any]] = []
    for a in _s3_assets():
        pub = _public_asset(a)
        if kind and pub["kind"] != kind:
            continue
        if tag:
            values = [v for vals in pub["tags"].values() for v in (vals if isinstance(vals, list) else [vals])]
            if tag not in values:
                continue
        out.append(pub)
    return {"count": len(out), "assets": out}


@app.post("/memes", status_code=202)
def create_meme(req: MemeRequest, background: BackgroundTasks,
                user: Dict[str, Any] = Depends(auth.require_user)) -> Dict[str, Any]:
    """
    Queue a new meme and return its ID right away.

    The row is saved as ``queued`` first. Rendering happens in a background task.

    Args:
        req: The request body (asset, text, position).
        background: FastAPI's background task runner.

    Returns:
        A dictionary with ``id``, ``status`` and ``status_url``.

    Raises:
        HTTPException: 404 if the asset is unknown.

    Example:
        >>> create_meme(MemeRequest(asset_id="img-001", text="HELLO"), BackgroundTasks())  # doctest: +SKIP
        {'id': '3f9c...', 'status': 'queued', 'status_url': '/memes/3f9c...'}
        >>> create_meme(MemeRequest(asset_id="clip-001", text="TOP", position="top"), BackgroundTasks())  # doctest: +SKIP
        {'id': '9ab1...', 'status': 'queued', 'status_url': '/memes/9ab1...'}
    """
    _find_asset(req.asset_id)  # 404 early if the asset is unknown
    meme_id = uuid.uuid4().hex
    db.execute(
        "INSERT INTO memes (id, asset_id, text, position, status, created_at) "
        "VALUES (:id, :asset_id, :text, :position, :status, :created_at)",
        {"id": meme_id, "asset_id": req.asset_id, "text": req.text,
         "position": req.position, "status": "queued", "created_at": int(time.time())},
    )
    background.add_task(_process_meme, meme_id, req.asset_id, req.text, req.position)
    return {"id": meme_id, "status": "queued", "status_url": f"/memes/{meme_id}"}


@app.get("/memes/{meme_id}")
def get_meme(meme_id: str, user: Dict[str, Any] = Depends(auth.require_user)) -> Dict[str, Any]:
    """
    Return a meme's status, and a download link once it is done.

    Args:
        meme_id: The ID returned by ``POST /memes``.

    Returns:
        A dictionary with ``id``, ``asset_id``, ``text``, ``position``, ``status``,
        ``error``, and ``output_url`` when the status is ``done``.

    Raises:
        HTTPException: 404 if no meme has that ID.

    Example:
        >>> get_meme("3f9c0a")  # doctest: +SKIP
        {'id': '3f9c0a', 'status': 'done', 'output_url': 'https://...', 'error': None, ...}
        >>> get_meme("unknown")  # doctest: +SKIP
        Traceback (most recent call last):
        HTTPException: 404
    """
    row = db.fetch_one("SELECT * FROM memes WHERE id = :id", {"id": meme_id})
    if row is None:
        raise HTTPException(status_code=404, detail="Meme not found")
    result: Dict[str, Any] = {
        "id": row["id"],
        "asset_id": row["asset_id"],
        "text": row["text"],
        "position": row["position"],
        "status": row["status"],
        "error": row["error"],
    }
    if row["status"] == "done" and row["output_key"]:
        ext = Path(row["output_key"]).suffix
        result["output_url"] = presigned_url(
            row["output_key"], download_name=f"soakingarri-meme-{meme_id}{ext}"
        )
        # Same file without the download header, for "Open full size" in the browser
        result["view_url"] = presigned_url(row["output_key"])
    return result


@app.get("/memes/{meme_id}/download")
def download_meme(meme_id: str, user: Dict[str, Any] = Depends(auth.require_user)) -> RedirectResponse:
    """
    Redirect to a finished meme's file, sent as a download with a clean file name.

    The redirect target is a short-lived S3 link whose response has
    ``Content-Disposition: attachment``, so the browser saves the file instead of
    opening it. Works for images and clips.

    Args:
        meme_id: The ID returned by ``POST /memes``.

    Returns:
        A 302 redirect to the signed download link.

    Raises:
        HTTPException: 404 if no meme has that ID; 409 if the meme is not done yet.

    Example:
        >>> download_meme("3f9c0a")  # doctest: +SKIP
        RedirectResponse(status_code=302, location='https://meme.images.s3...')
        >>> download_meme("still-rendering")  # doctest: +SKIP
        Traceback (most recent call last):
        HTTPException: 409
    """
    row = db.fetch_one("SELECT status, output_key FROM memes WHERE id = :id", {"id": meme_id})
    if row is None:
        raise HTTPException(status_code=404, detail="Meme not found")
    if row["status"] != "done" or not row["output_key"]:
        raise HTTPException(status_code=409, detail=f"Meme is not ready (status: {row['status']})")
    key: str = row["output_key"]
    ext = Path(key).suffix
    url = s3_client().generate_presigned_url(
        "get_object",
        Params={
            "Bucket": S3_BUCKET,
            "Key": key,
            "ResponseContentDisposition": f'attachment; filename="soakingarri-meme-{meme_id}{ext}"',
        },
        ExpiresIn=300,
    )
    return RedirectResponse(url, status_code=302)
