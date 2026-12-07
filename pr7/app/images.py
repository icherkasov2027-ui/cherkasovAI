from __future__ import annotations
import base64
import io
import os
import time
from dataclasses import dataclass
from PIL import Image, ImageOps, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 40_000_000


@dataclass
class PreparedImage:
    data_url: str
    original_size: tuple[int, int]
    prepared_size: tuple[int, int]
    sent_bytes: int
    format: str
    prep_time_sec: float


def prepare_image(file_bytes: bytes, filename: str = "") -> PreparedImage:
    t0 = time.perf_counter()

    if not file_bytes or len(file_bytes) == 0:
        raise ValueError("Файл порожній (0 байтів).")

    max_mb = float(os.getenv("MAX_FILE_SIZE_MB", "10"))
    if len(file_bytes) > max_mb * 1024 * 1024:
        raise ValueError(f"Файл завеликий (максимум {max_mb} МБ).")

    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.verify()
        img = Image.open(io.BytesIO(file_bytes))
    except (UnidentifiedImageError, Exception) as e:
        raise ValueError(f"Файл не є коректним зображенням: {e}")

    img = ImageOps.exif_transpose(img)
    original_size = img.size

    if original_size[0] < 200 or original_size[1] < 200:
        raise ValueError(
            f"Зображення замале ({original_size[0]}×{original_size[1]} пікселів). Перезніміть документ."
        )

    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    max_dim = int(os.getenv("MAX_IMAGE_DIMENSION", "1600"))
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    prepared_size = img.size
    out_format = os.getenv("IMAGE_FORMAT", "PNG").upper()
    if out_format not in ("PNG", "JPEG"):
        out_format = "PNG"

    buf = io.BytesIO()
    if out_format == "JPEG":
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.save(buf, format="JPEG", quality=90)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"

    raw_out = buf.getvalue()
    b64 = base64.b64encode(raw_out).decode("utf-8")
    data_url = f"data:{mime};base64,{b64}"
    prep_time_sec = round(time.perf_counter() - t0, 4)

    return PreparedImage(
        data_url=data_url,
        original_size=original_size,
        prepared_size=prepared_size,
        sent_bytes=len(raw_out),
        format=out_format,
        prep_time_sec=prep_time_sec,
    )