"""
AWS Lambda clip renderer for SoakinGarri.

Input event (JSON):
    {"key": "clips/sg_7caa6d40b3_clip_000.mp4",   # source clip in the bucket
     "text": "HELLO CLIP",
     "position": "bottom",                         # top | middle | bottom
     "out_key": "memes/test-clip.mp4"}             # optional; uploads the result when given

Returns the stage timings in seconds, so the render speed can be compared with Fargate.

Example:
    >>> handler({"key": "clips/sg_7caa6d40b3_clip_000.mp4", "text": "HELLO"}, None)  # doctest: +SKIP
    {'download_s': 0.2, 'render_s': 25.1, 'upload_s': 0.0, 'total_s': 25.4}
"""

import os
import subprocess
import tempfile
import time
from typing import Any, Dict

import boto3
from PIL import Image, ImageDraw, ImageFont

BUCKET: str = os.getenv("BUCKET", "meme.images")
FONT_PATH: str = os.getenv("FONT_PATH", "/var/task/font.ttf")
s3 = boto3.client("s3", region_name=os.getenv("AWS_REGION", "us-east-2"))


def handler(event: Dict[str, Any], context: Any) -> Dict[str, float]:
    """
    Download a clip, draw the caption with the ultrafast encoder, and time each stage.

    Args:
        event: The input described in the module docstring.
        context: The Lambda context object (unused).

    Returns:
        A dictionary of stage timings in seconds.

    Example:
        >>> handler({"key": "clips/sg_7caa6d40b3_clip_000.mp4", "text": "HELLO"}, None)  # doctest: +SKIP
        {'download_s': 0.2, 'render_s': 25.1, 'upload_s': 0.0, 'total_s': 25.4}
    """
    t0 = time.time()
    work = tempfile.mkdtemp(dir="/tmp")
    src = os.path.join(work, "in.mp4")
    dst = os.path.join(work, "out.mp4")
    txt = os.path.join(work, "caption.txt")

    s3.download_file(BUCKET, event["key"], src)
    t_dl = time.time()

    # Size of the clip, so the caption image matches it exactly
    w, h = map(int, subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", src], check=True, capture_output=True, text=True).stdout.strip().split(","))

    # Draw the caption on a transparent image with Pillow, as the image renderer does
    overlay_png = os.path.join(work, "caption.png")
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    size = max(16, h // 12)
    font = ImageFont.truetype(FONT_PATH, size)
    text = event["text"]
    tw = draw.textbbox((0, 0), text, font=font)[2]
    th = draw.textbbox((0, 0), text, font=font)[3]
    position = event.get("position", "bottom")
    y = 20 if position == "top" else ((h - th) // 2 if position == "middle" else h - th - 30)
    draw.text(((w - tw) // 2, y), text, font=font, fill="#F59E0B",
              stroke_width=max(2, size // 12), stroke_fill="black")
    canvas.save(overlay_png)
    t_caption = time.time()

    # Lay the caption over every frame; no text filter needed
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", src, "-loop", "1", "-i", overlay_png,
                    "-filter_complex", "[0:v][1:v]overlay=0:0,format=yuv420p",
                    "-shortest", "-an", "-c:v", "libx264", "-preset", "ultrafast", dst], check=True)
    t_render = time.time()

    upload_s = 0.0
    if event.get("out_key"):
        s3.upload_file(dst, BUCKET, event["out_key"], ExtraArgs={"ContentType": "video/mp4"})
        upload_s = round(time.time() - t_render, 2)

    return {
        "download_s": round(t_dl - t0, 2),
        "render_s": round(t_render - t_dl, 2),
        "upload_s": upload_s,
        "total_s": round(time.time() - t0, 2),
    }
