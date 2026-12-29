"""
Real-ESRGAN image upscaler, run inside its own virtualenv.

This helper is kept separate from ``image_video_extractor1.0.py`` so that
PyTorch, basicsr and realesrgan stay out of the main project environment. The
extractor calls this file with the Real-ESRGAN interpreter, which by default is
``~/venvs/realesrgan/bin/python``. Override it with the
``SOAKINGARRI_ESRGAN_PYTHON`` environment variable.

Two modes:

    Single image (writes via a temp file, then renames):
        python esrgan_upscale.py input.jpg output.jpg --scale 2

    Folder (loads the model once, upscales every image in the folder):
        python esrgan_upscale.py frames_in/ frames_out/ --scale 2

Both modes accept ``--weights`` (default ``~/venvs/realesrgan/weights/RealESRGAN_x4plus.pth``).

Example:
    >>> # Run from the shell, not imported:
    >>> # python esrgan_upscale.py frame.jpg frame_2x.jpg --scale 2
"""

import argparse
import os
from pathlib import Path
from typing import Any, Iterable, Tuple

IMAGE_SUFFIXES: set = {".jpg", ".jpeg", ".png"}


def pick_device() -> str:
    """
    Return ``"mps"`` on Apple Silicon when available, otherwise ``"cpu"``.

    Returns:
        The device name to pass to Real-ESRGAN.

    Example:
        >>> pick_device() in ("mps", "cpu")
        True
        >>> pick_device()  # doctest: +SKIP
        'mps'
    """
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_upsampler(weights: Path) -> Any:
    """
    Build a RealESRGAN upsampler for the x4plus model.

    Loading the model is the slow part, so callers should load it once and
    reuse it for many images.

    Args:
        weights: Path to ``RealESRGAN_x4plus.pth``.

    Returns:
        A ``RealESRGANer`` instance.

    Raises:
        FileNotFoundError: If the weights file is missing.

    Example:
        >>> up = load_upsampler(Path("RealESRGAN_x4plus.pth"))  # doctest: +SKIP
        >>> type(up).__name__  # doctest: +SKIP
        'RealESRGANer'
    """
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer

    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found: {weights}")
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23,
                    num_grow_ch=32, scale=4)
    return RealESRGANer(scale=4, model_path=str(weights), model=model,
                        tile=0, half=False, device=pick_device())


def _enhance_to(upsampler: Any, src: Path, dst: Path, scale: float) -> Tuple[tuple, tuple]:
    """
    Upscale one file with an existing upsampler and write it to ``dst``.

    The output is written to a temporary name first and then renamed, so an
    interrupted run never leaves a half-written file.

    Args:
        upsampler: A ``RealESRGANer`` from ``load_upsampler``.
        src: Input image path.
        dst: Output image path.
        scale: Final scale factor, for example 2.

    Returns:
        ``(input_shape, output_shape)`` as ``(height, width)`` tuples.

    Raises:
        FileNotFoundError: If ``src`` does not exist.
        RuntimeError: If OpenCV cannot read or write the image.

    Example:
        >>> up = load_upsampler(Path("RealESRGAN_x4plus.pth"))  # doctest: +SKIP
        >>> _enhance_to(up, Path("frame.jpg"), Path("out/frame.jpg"), 2)  # doctest: +SKIP
        ((240, 320), (480, 640))
    """
    import cv2

    if not src.exists():
        raise FileNotFoundError(f"Input image not found: {src}")
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"OpenCV could not read image: {src}")

    out, _ = upsampler.enhance(img, outscale=scale)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp" + dst.suffix)
    if not cv2.imwrite(str(tmp), out):
        raise RuntimeError(f"Could not write output: {tmp}")
    os.replace(tmp, dst)
    return img.shape[:2], out.shape[:2]


def upscale(src: Path, dst: Path, weights: Path, scale: float) -> Tuple[tuple, tuple]:
    """
    Upscale one image and save it to ``dst``.

    The model is always 4x internally. ``scale`` sets the final size, so 2
    means the output is half the 4x result, which is still a sharpened upscale.

    Args:
        src: Input image path (JPEG or PNG).
        dst: Output image path. Its suffix sets the output format.
        weights: Path to ``RealESRGAN_x4plus.pth``.
        scale: Final scale factor, for example 2 or 4.

    Returns:
        ``(input_shape, output_shape)`` as ``(height, width)`` tuples.

    Raises:
        FileNotFoundError: If the input image or weights file is missing.
        RuntimeError: If OpenCV cannot read the input image.

    Example:
        >>> upscale(Path("frame.jpg"), Path("frame_2x.jpg"),
        ...         Path("RealESRGAN_x4plus.pth"), 2)  # doctest: +SKIP
        ((240, 320), (480, 640))
        >>> upscale(Path("frame.png"), Path("frame_4x.png"),
        ...         Path("RealESRGAN_x4plus.pth"), 4)  # doctest: +SKIP
        ((240, 320), (960, 1280))
    """
    return _enhance_to(load_upsampler(weights), src, dst, scale)


def upscale_folder(src_dir: Path, dst_dir: Path, weights: Path, scale: float) -> int:
    """
    Upscale every image in ``src_dir`` into ``dst_dir``, keeping file names.

    The model is loaded once for the whole folder. Files are processed in
    sorted order. Only ``.jpg``, ``.jpeg`` and ``.png`` files are used.

    Args:
        src_dir: Folder of input images.
        dst_dir: Folder for the upscaled images. Created if needed.
        weights: Path to ``RealESRGAN_x4plus.pth``.
        scale: Final scale factor.

    Returns:
        The number of images written.

    Example:
        >>> upscale_folder(Path("frames_in"), Path("frames_out"),
        ...                Path("RealESRGAN_x4plus.pth"), 2)  # doctest: +SKIP
        30
        >>> upscale_folder(Path("clip_frames"), Path("clip_up"),
        ...                Path("RealESRGAN_x4plus.pth"), 4)  # doctest: +SKIP
        200
    """
    images: Iterable[Path] = sorted(
        p for p in src_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
    )
    upsampler = load_upsampler(weights)
    count = 0
    for p in images:
        _enhance_to(upsampler, p, dst_dir / p.name, scale)
        count += 1
    return count


def main() -> None:
    """
    Parse command-line arguments and upscale one image or a whole folder.

    If ``input`` is a directory, every image in it is upscaled into ``output``.
    Otherwise ``input`` is a single image written to ``output``.

    Example:
        >>> # Shell usage:
        >>> # python esrgan_upscale.py frame.jpg frame_2x.jpg --scale 2  # doctest: +SKIP
        >>> # python esrgan_upscale.py frames_in/ frames_out/ --scale 4  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description="Upscale images with Real-ESRGAN.")
    parser.add_argument("input", type=Path, help="image file, or folder of images")
    parser.add_argument("output", type=Path, help="output file, or output folder")
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--weights", type=Path,
                        default=Path.home() / "venvs/realesrgan/weights/RealESRGAN_x4plus.pth")
    args = parser.parse_args()
    weights = args.weights.expanduser()

    if args.input.is_dir():
        n = upscale_folder(args.input, args.output, weights, args.scale)
        print(f"upscaled {n} images into {args.output}")
    else:
        before, after = upscale(args.input, args.output, weights, args.scale)
        print(f"upscaled {before} -> {after}: {args.output}")


if __name__ == "__main__":
    main()
