#!/usr/bin/env python3
"""Curate and sanitize images into chronicle/assets/ (resize + strip EXIF, atomic writes)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ChroniclePaths, atomic_write_json  # noqa: E402


def import_media(
    source_path: Path,
    dest_name: str,
    paths: ChroniclePaths,
    category: str = "agent_generated",
    caption: str = "",
    credit: str = "",
    max_width: int = 1400,
    quality: int = 86,
) -> Path:
    """Copy, orient, optionally downscale, strip EXIF, and atomically write an image to assets/."""
    if not source_path.exists():
        raise FileNotFoundError(f"Source image not found: {source_path}")

    paths.assets_dir.mkdir(parents=True, exist_ok=True)
    dest_path = paths.assets_dir / dest_name
    ext = dest_path.suffix.lower()

    with Image.open(source_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        if max_width > 0 and img.width > max_width:
            ratio = max_width / float(img.width)
            new_h = max(1, int(round(img.height * ratio)))
            img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)

        # Recreate a clean image without EXIF/metadata chunks
        clean_mode = img.mode
        if ext in (".jpg", ".jpeg"):
            if clean_mode not in ("RGB", "L"):
                img = img.convert("RGB")
                clean_mode = "RGB"
        elif clean_mode == "P":
            img = img.convert("RGBA")
            clean_mode = "RGBA"

        clean = Image.new(clean_mode, img.size)
        pixel_data = (
            img.get_flattened_data()
            if hasattr(img, "get_flattened_data")
            else list(img.getdata())
        )
        clean.putdata(pixel_data)

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{dest_name}.", suffix=ext or ".png", dir=str(paths.assets_dir)
        )
        os.close(fd)
        try:
            save_kwargs: dict[str, Any] = {}
            if ext in (".jpg", ".jpeg"):
                save_kwargs = {"format": "JPEG", "quality": quality, "optimize": True}
            elif ext == ".webp":
                save_kwargs = {"format": "WEBP", "quality": quality}
            else:
                save_kwargs = {"format": "PNG", "optimize": True}
            clean.save(tmp_name, **save_kwargs)
            os.chmod(tmp_name, 0o644)
            os.replace(tmp_name, dest_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    manifest_path = paths.assets_dir / "manifest.json"
    manifest: dict[str, Any] = {"images": []}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    images = [item for item in manifest.get("images", []) if item.get("asset") != dest_name]
    images.append(
        {
            "asset": dest_name,
            "source_basename": source_path.name,
            "category": category,
            "caption": caption,
            "credit": credit,
            "exif_stripped": True,
            "width": clean.width,
            "height": clean.height,
            "imported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    )
    images.sort(key=lambda x: x["asset"])
    manifest["images"] = images
    atomic_write_json(manifest_path, manifest)
    return dest_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Import and EXIF-strip an image into chronicle/assets/.")
    parser.add_argument("source", help="Path to source image")
    parser.add_argument("--name", required=True, help="Target filename inside chronicle/assets/")
    parser.add_argument(
        "--category",
        default="agent_generated",
        choices=["agent_generated", "nvr", "artwork", "diagram", "other"],
        help="Image provenance category for review",
    )
    parser.add_argument("--caption", default="", help="Short caption/description")
    parser.add_argument("--credit", default="", help="Attribution (e.g. Thunk, Wisp, April)")
    parser.add_argument("--max-width", type=int, default=1400, help="Max width in pixels")
    args = parser.parse_args()

    paths = ChroniclePaths.default()
    out = import_media(
        Path(args.source),
        dest_name=args.name,
        paths=paths,
        category=args.category,
        caption=args.caption,
        credit=args.credit,
        max_width=args.max_width,
    )
    print(f"Imported clean image -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
