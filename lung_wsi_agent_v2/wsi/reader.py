"""WSI reader with OpenSlide support and mock fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


class WSIReader:
    """Read WSI regions through OpenSlide when available, otherwise mock images."""

    def __init__(self, wsi_path: str | Path, force_mock: bool = False) -> None:
        self.wsi_path = Path(wsi_path)
        self.mock_mode = False
        self._slide: Any = None
        self._mock_read_region_warning_emitted = False
        self._slide_dimensions: tuple[int, int] = (80_000, 60_000)
        self._level_dimensions: list[tuple[int, int]] = [
            (80_000, 60_000),
            (40_000, 30_000),
            (20_000, 15_000),
            (10_000, 7_500),
        ]
        self._level_downsamples: list[float] = [1.0, 2.0, 4.0, 8.0]
        self._objective_power: float | None = 40.0
        self._mpp_x: float | None = 0.25
        self._mpp_y: float | None = 0.25

        if force_mock:
            self.mock_mode = True
            logger.warning("WSIReader using configured mock mode.", extra={"wsi_path": str(self.wsi_path)})
            return

        try:
            import openslide  # type: ignore

            self._slide = openslide.OpenSlide(str(self.wsi_path))
            self._load_slide_metadata(openslide)
        except Exception as exc:  # pragma: no cover - optional OpenSlide/local slide
            self.mock_mode = True
            logger.warning(
                "OpenSlide unavailable or slide could not be opened; using mock WSI fallback.",
                extra={"wsi_path": str(self.wsi_path), "error": str(exc)},
            )

    @property
    def slide_dimensions(self) -> tuple[int, int]:
        """Return level-0 slide dimensions."""
        return self._slide_dimensions

    @property
    def level_count(self) -> int:
        """Return the number of pyramid levels."""
        return len(self._level_dimensions)

    @property
    def level_dimensions(self) -> list[tuple[int, int]]:
        """Return dimensions for all pyramid levels."""
        return self._level_dimensions

    @property
    def level_downsamples(self) -> list[float]:
        """Return downsample factors for all pyramid levels."""
        return self._level_downsamples

    @property
    def objective_power(self) -> float | None:
        """Return slide objective power when known."""
        return self._objective_power

    @property
    def mpp_x(self) -> float | None:
        """Return microns per pixel in x when known."""
        return self._mpp_x

    @property
    def mpp_y(self) -> float | None:
        """Return microns per pixel in y when known."""
        return self._mpp_y

    def read_region(self, x: int, y: int, level: int, width: int, height: int) -> Image.Image:
        """Read a WSI region using level-0 x/y and target-level width/height."""
        if self.mock_mode or self._slide is None:
            if not self._mock_read_region_warning_emitted:
                logger.warning(
                    "Returning mock read_region images.",
                    extra={"x": x, "y": y, "openslide_level": level, "width": width, "height": height},
                )
                self._mock_read_region_warning_emitted = True
            return self._mock_region(width=width, height=height, label=f"L{level} ({x},{y})")
        try:
            return self._slide.read_region((x, y), level, (width, height)).convert("RGB")
        except Exception as exc:  # pragma: no cover - optional OpenSlide/local slide
            self.mock_mode = True
            logger.warning(
                "OpenSlide read_region failed; switching to mock WSI fallback.",
                extra={"x": x, "y": y, "openslide_level": level, "width": width, "height": height, "error": str(exc)},
            )
            return self._mock_region(width=width, height=height, label=f"L{level} ({x},{y})")

    def get_thumbnail(self, max_size: int) -> Image.Image:
        """Return a slide thumbnail no larger than max_size on either axis."""
        if self.mock_mode or self._slide is None:
            width, height = self.slide_dimensions
            scale = min(max_size / width, max_size / height)
            thumb_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            return self._mock_region(width=thumb_size[0], height=thumb_size[1], label="mock WSI thumbnail")
        try:
            return self._slide.get_thumbnail((max_size, max_size)).convert("RGB")
        except Exception as exc:  # pragma: no cover - optional OpenSlide/local slide
            self.mock_mode = True
            logger.warning(
                "OpenSlide get_thumbnail failed; switching to mock WSI fallback.",
                extra={"max_size": max_size, "error": str(exc)},
            )
            width, height = self.slide_dimensions
            scale = min(max_size / width, max_size / height)
            thumb_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            return self._mock_region(width=thumb_size[0], height=thumb_size[1], label="mock WSI thumbnail")

    def save_thumbnail(self, output_dir: str | Path, max_size: int = 2048) -> str:
        """Save a slide thumbnail to output_dir/thumbnail.png and return its path."""
        path = Path(output_dir) / "thumbnail.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.get_thumbnail(max_size).save(path)
        return str(path)

    def close(self) -> None:
        """Release the underlying OpenSlide handle, if one is open."""
        slide = self._slide
        self._slide = None
        close = getattr(slide, "close", None)
        if callable(close):
            close()

    def _load_slide_metadata(self, openslide_module: Any) -> None:
        """Load OpenSlide metadata."""
        self._slide_dimensions = tuple(self._slide.dimensions)
        self._level_dimensions = [tuple(dim) for dim in self._slide.level_dimensions]
        self._level_downsamples = [float(value) for value in self._slide.level_downsamples]
        props = self._slide.properties
        objective_key = getattr(openslide_module, "PROPERTY_NAME_OBJECTIVE_POWER", "openslide.objective-power")
        mpp_x_key = getattr(openslide_module, "PROPERTY_NAME_MPP_X", "openslide.mpp-x")
        mpp_y_key = getattr(openslide_module, "PROPERTY_NAME_MPP_Y", "openslide.mpp-y")
        self._objective_power = self._read_float_property(props, objective_key)
        self._mpp_x = self._read_float_property(props, mpp_x_key)
        self._mpp_y = self._read_float_property(props, mpp_y_key)

    def _read_float_property(self, props: Any, key: str) -> float | None:
        """Read a float metadata property."""
        value = props.get(key)
        if value is None:
            return None
        try:
            return float(value)
        except ValueError:
            return None

    def _mock_region(self, width: int, height: int, label: str) -> Image.Image:
        """Create a deterministic placeholder image for mock mode."""
        image = Image.new("RGB", (width, height), color=(238, 226, 232))
        draw = ImageDraw.Draw(image)
        draw.rectangle((8, 8, max(9, width - 9), max(9, height - 9)), outline=(130, 80, 110), width=3)
        draw.rectangle((width // 5, height // 5, width * 4 // 5, height * 4 // 5), fill=(211, 154, 173))
        draw.text((24, 24), label, fill=(70, 45, 60))
        return image
