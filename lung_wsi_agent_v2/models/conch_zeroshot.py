"""CONCH text-image similarity helpers used by Stage 1."""

from __future__ import annotations

from typing import Any
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def tokenize_texts(tokenizer, texts: list[str]) -> torch.Tensor:
    """Tokenize text prompts for CONCH."""
    if hasattr(tokenizer, "batch_encode_plus"):
        tokens = tokenizer.batch_encode_plus(
            texts,
            max_length=127,
            add_special_tokens=True,
            return_token_type_ids=False,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"]
    else:
        enc = tokenizer(
            texts,
            max_length=127,
            add_special_tokens=True,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = enc["input_ids"]
    return F.pad(input_ids, (0, 1), value=tokenizer.pad_token_id)


@torch.no_grad()
def build_zero_shot_classifier_ensemble(
    model: Any,
    prompt: dict[str, Any],
    device: str,
) -> tuple[torch.Tensor, list[str]]:
    """Build class prototypes from classname-synonym x template ensemble."""
    from conch.open_clip_custom import get_tokenizer  # type: ignore

    class_order = prompt["class_order"]
    templates = prompt["templates"]
    tokenizer = get_tokenizer()
    prototypes = []
    for class_name in class_order:
        raw_names = prompt["classnames"][class_name]
        names = raw_names if isinstance(raw_names, list) else [raw_names]
        all_texts: list[str] = []
        for one_name in names:
            all_texts.extend([tpl.replace("CLASSNAME", one_name) for tpl in templates])
        token_ids = tokenize_texts(tokenizer, all_texts).to(device)
        text_features = model.encode_text(token_ids)
        text_features = F.normalize(text_features, dim=-1)
        prototype = text_features.mean(dim=0)
        prototype = prototype / prototype.norm().clamp(min=1e-8)
        prototypes.append(prototype)
    return torch.stack(prototypes, dim=1), class_order


@torch.no_grad()
def build_morphology_prompt_embeddings(
    model: Any,
    morphology_groups: dict[str, Any],
    device: str,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Encode independent positive/confounder prompt sets without a class softmax."""
    from conch.open_clip_custom import get_tokenizer  # type: ignore

    tokenizer = get_tokenizer()
    encoded: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for concept, group in morphology_groups.items():
        positive_prompts = list(group.positive_prompts)
        confounder_prompts = list(group.confounder_prompts)
        if not positive_prompts or not confounder_prompts:
            raise ValueError(f"morphology concept {concept} requires positive and confounder prompts")
        positive_ids = tokenize_texts(tokenizer, positive_prompts).to(device)
        confounder_ids = tokenize_texts(tokenizer, confounder_prompts).to(device)
        positive = F.normalize(model.encode_text(positive_ids), dim=-1)
        confounders = F.normalize(model.encode_text(confounder_ids), dim=-1)
        encoded[concept] = (positive, confounders)
    return encoded


@torch.no_grad()
def compute_morphology_scores(
    image_embeddings: np.ndarray,
    morphology_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
    logit_scale: float,
) -> list[dict[str, dict[str, float]]]:
    """Compute per-concept positive-vs-confounder sigmoid margins for each image."""
    if len(image_embeddings) == 0:
        return []
    images = F.normalize(torch.from_numpy(image_embeddings).float(), dim=-1)
    results: list[dict[str, dict[str, float]]] = [dict() for _ in range(len(images))]
    scale = float(logit_scale or 1.0)
    for concept, (positive, confounders) in morphology_embeddings.items():
        positive_cpu = F.normalize(positive.detach().cpu().float(), dim=-1)
        confounder_cpu = F.normalize(confounders.detach().cpu().float(), dim=-1)
        positive_logits = (images @ positive_cpu.T) * scale
        confounder_logits = (images @ confounder_cpu.T) * scale
        positive_aggregate = torch.logsumexp(positive_logits, dim=-1) - math.log(
            positive_cpu.shape[0]
        )
        confounder_aggregate = torch.logsumexp(confounder_logits, dim=-1) - math.log(
            confounder_cpu.shape[0]
        )
        margin = positive_aggregate - confounder_aggregate
        scores = torch.sigmoid(margin)
        for index in range(len(images)):
            results[index][concept] = {
                "positive_aggregate": float(positive_aggregate[index].item()),
                "confounder_aggregate": float(confounder_aggregate[index].item()),
                "margin": float(margin[index].item()),
                "score": float(scores[index].item()),
            }
    return results


@torch.no_grad()
def embed_images(model: Any, images: list[Image.Image], preprocess: Any, device: str) -> np.ndarray:
    """Embed images with CONCH."""
    if not images:
        return np.zeros((0, 0), dtype=np.float32)
    batch = torch.stack([preprocess(img.convert("RGB")) for img in images]).to(device)
    # CONCH `encode_image` (proj_contrast=True, normalize=True by default) already
    # projects into the contrastive space and L2-normalizes. Calling
    # `visual.forward_project` again would project a second time and break
    # image-text alignment, so we use the output directly.
    emb = model.encode_image(batch)
    emb = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return emb.cpu().numpy().astype(np.float32)


@torch.no_grad()
def get_logit_scale(model: Any) -> float:
    """Return CONCH's learned temperature (logit_scale.exp()) for zero-shot scoring."""
    logit_scale = getattr(model, "logit_scale", None)
    if logit_scale is None:
        return 1.0
    return float(logit_scale.exp().item())


@torch.no_grad()
def score_embeddings(
    features: np.ndarray,
    classifier: torch.Tensor,
    class_order: list[str],
    logit_scale: float = 1.0,
) -> np.ndarray:
    """Score image embeddings against text-classifier prototypes.

    The cosine similarities are scaled by CONCH's learned ``logit_scale``
    (``exp(log(1/0.07)) ~= 14.3``) before they are consumed by softmax. Without
    this temperature the raw cosine values (|.| < ~0.3) collapse to a near-uniform
    distribution after softmax, which makes the concept scores look random.
    """
    feat = torch.from_numpy(features).float()
    feat = F.normalize(feat, dim=-1)
    logits = feat @ classifier.cpu()
    return (logits * float(logit_scale)).numpy()
