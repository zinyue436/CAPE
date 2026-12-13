"""Official MUSK zero-shot scorer used as the primary Stage 1 ROI ranker.

This module intentionally keeps MUSK separate from the CONCH concept index.
MUSK determines the candidate order; CONCH remains an auxiliary semantic and
retrieval signal for the selected regions.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from PIL import Image

from lung_wsi_agent_v2.config import AppConfig
from lung_wsi_agent_v2.schemas import VisualUnit


class _SentencePieceXLMRobertaCompat:
    """Minimal legacy XLM-R tokenizer API for Transformers 5 compatibility."""

    bos_token_id = 0
    pad_token_id = 1
    eos_token_id = 2
    unk_token_id = 3

    def __init__(self, model_path: Path) -> None:
        import sentencepiece as sentencepiece

        self._processor = sentencepiece.SentencePieceProcessor(model_file=str(model_path))
        if self._processor.vocab_size() <= 0:
            raise ValueError(f"SentencePiece vocabulary is empty: {model_path}")

    def encode(self, text: str) -> list[int]:
        """Match the legacy Hugging Face XLM-R id mapping and special tokens."""
        sentencepiece_ids = self._processor.encode(text, out_type=int)
        token_ids = [
            self.unk_token_id if token_id == self._processor.unk_id() else int(token_id) + 1
            for token_id in sentencepiece_ids
        ]
        return [self.bos_token_id, *token_ids, self.eos_token_id]


def _load_xlm_roberta_tokenizer(tokenizer_path: Path):
    """Load the legacy tokenizer, falling back when Transformers 5 changed its constructor."""
    from transformers import XLMRobertaTokenizer

    try:
        tokenizer = XLMRobertaTokenizer(str(tokenizer_path))
        encoded = tokenizer.encode("histopathology")
        if len(tokenizer) > 1000 and len(encoded) > 2:
            return tokenizer
    except (TypeError, ValueError):
        pass
    return _SentencePieceXLMRobertaCompat(tokenizer_path)


@dataclass(frozen=True)
class MUSKROIResult:
    """Primary zero-shot suspiciousness result for one ROI candidate."""

    suspicious_margin: float
    suspicious_probability: float


class MUSKROIRanker:
    """Batch-score candidate ROIs with the official local MUSK implementation."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._tokenizer_helper = None
        self._prototypes = None
        self._device = None
        self._readers: dict[str, object] = {}
        self._reader_lock = Lock()

    def score_regions(self, regions: list[VisualUnit]) -> dict[str, MUSKROIResult]:
        """Score every supplied candidate; failures are deliberately not silent."""
        if not regions:
            return {}
        self._ensure_loaded()
        import torch
        import torch.nn.functional as functional

        assert self._model is not None
        assert self._preprocess is not None
        assert self._prototypes is not None
        assert self._device is not None
        batch_size = int(self.config.runtime.musk.batch_size)
        results: dict[str, MUSKROIResult] = {}
        for start in range(0, len(regions), batch_size):
            batch_regions = regions[start : start + batch_size]
            images = [self._read_region_image(region) for region in batch_regions]
            batch = torch.stack([self._preprocess(image) for image in images]).to(self._device)
            with torch.inference_mode(), torch.autocast(
                device_type=self._device.type,
                enabled=self._device.type == "cuda",
            ):
                image_features, _ = self._model(
                    image=batch,
                    with_head=True,
                    out_norm=True,
                    ms_aug=False,
                    return_global=True,
                )
                image_features = functional.normalize(image_features.float(), dim=-1)
                logits = self._logit_scale() * image_features @ self._prototypes
                probabilities = logits.softmax(dim=1)
                margins = logits[:, 0] - torch.logsumexp(logits[:, 1:], dim=1)
            for region, margin, probability in zip(
                batch_regions,
                margins.detach().cpu().tolist(),
                probabilities[:, 0].detach().cpu().tolist(),
            ):
                results[region.unit_id] = MUSKROIResult(
                    suspicious_margin=float(margin),
                    suspicious_probability=float(probability),
                )
        return results

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from torchvision import transforms
            import timm
        except ImportError as exc:
            raise RuntimeError("MUSK ROI selection requires torch, torchvision, timm, and transformers") from exc

        assets = self.config.runtime.musk
        checkpoint = Path(assets.checkpoint_path).expanduser()
        tokenizer_path = Path(assets.tokenizer_path).expanduser()
        source_root = Path(assets.source_root).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"MUSK checkpoint is missing: {checkpoint}")
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"MUSK tokenizer is missing: {tokenizer_path}")
        package_root, package_name = _musk_package_root(source_root)
        if str(package_root) not in sys.path:
            sys.path.insert(0, str(package_root))
        try:
            modeling = importlib.import_module(f"{package_name}.modeling")
            utils = importlib.import_module(f"{package_name}.utils")
            del modeling  # Import registers musk_large_patch16_384 with timm.
            model = timm.create_model("musk_large_patch16_384", pretrained=False)
            utils.load_model_and_may_interpolate(str(checkpoint), model, "model|module", "")
            tokenizer = _load_xlm_roberta_tokenizer(tokenizer_path)
        except Exception as exc:
            raise RuntimeError(f"Official local MUSK loader failed: {type(exc).__name__}: {exc}") from exc

        device = torch.device(assets.device)
        model = model.to(device).eval()
        preprocess = transforms.Compose(
            [
                transforms.Resize(384, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                transforms.CenterCrop(384),
                transforms.Lambda(lambda image: image.convert("RGB")),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ]
        )
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = tokenizer
        self._tokenizer_helper = utils.xlm_tokenizer
        self._device = device
        self._prototypes = self._build_text_prototypes()

    def _build_text_prototypes(self):
        import torch
        import torch.nn.functional as functional

        assert self._model is not None
        assert self._tokenizer is not None
        assert self._tokenizer_helper is not None
        assert self._device is not None
        assets = self.config.runtime.musk
        classes = [assets.positive_prompts, assets.negative_prompts, assets.artifact_prompts]
        prototypes = []
        for phrases in classes:
            texts = [template.replace("CLASSNAME", phrase) for phrase in phrases for template in assets.prompt_templates]
            encoded = [self._tokenizer_helper(text, self._tokenizer, max_len=100) for text in texts]
            token_ids = torch.tensor([value[0] for value in encoded], dtype=torch.long, device=self._device)
            padding = torch.tensor([value[1] for value in encoded], dtype=torch.bool, device=self._device)
            with torch.inference_mode():
                _, text_features = self._model(
                    text_description=token_ids,
                    padding_mask=padding,
                    with_head=True,
                    out_norm=True,
                    ms_aug=False,
                    return_global=True,
                )
            text_features = functional.normalize(text_features.float(), dim=-1)
            prototypes.append(functional.normalize(text_features.mean(dim=0), dim=0))
        return torch.stack(prototypes, dim=1).to(self._device)

    def _logit_scale(self):
        import torch

        assert self._model is not None
        assert self._device is not None
        value = getattr(self._model, "logit_scale", None)
        if value is None:
            return torch.ones((), device=self._device)
        return value.exp() if torch.is_tensor(value) else torch.as_tensor(value, device=self._device).exp()

    def release_slide_resources(self) -> None:
        """Close per-slide WSI handles without unloading MUSK or its prototypes."""
        with self._reader_lock:
            for reader in self._readers.values():
                close = getattr(reader, "close", None)
                if callable(close):
                    close()
            self._readers.clear()

    def _read_region_image(self, region: VisualUnit) -> Image.Image:
        if region.image_path and Path(region.image_path).is_file():
            with Image.open(region.image_path) as image:
                return image.convert("RGB")
        if region.lazy_crop is None:
            raise ValueError(f"ROI {region.unit_id} has no image_path or lazy_crop")
        from lung_wsi_agent_v2.wsi.reader import WSIReader

        pointer = region.lazy_crop
        with self._reader_lock:
            reader = self._readers.get(pointer.wsi_path)
            if reader is None:
                reader = WSIReader(pointer.wsi_path, force_mock=self.config.mock_mode)
                self._readers[pointer.wsi_path] = reader
            bbox = pointer.level0_bbox
            image = reader.read_region(bbox.x, bbox.y, 0, bbox.width, bbox.height).convert("RGB")
        if pointer.output_size:
            image.thumbnail((pointer.output_size, pointer.output_size))
        return image


def _musk_package_root(source_root: Path) -> tuple[Path, str]:
    """Resolve either a checkout root containing MUSK/ or the MUSK directory itself."""
    if source_root.name.lower() == "musk" and (source_root / "modeling.py").is_file():
        return source_root.parent, source_root.name
    for package_name in ("MUSK", "musk"):
        package = source_root / package_name
        if (package / "modeling.py").is_file() and (package / "utils.py").is_file():
            return source_root, package_name
    raise FileNotFoundError(f"MUSK source package was not found below: {source_root}")
