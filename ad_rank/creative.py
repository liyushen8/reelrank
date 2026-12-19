"""Separate controlled simulation. No image is joined to Criteo traffic."""

import io
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

from train import run

LABELS = "airplane automobile bird cat deer dog frog horse ship truck".split()
MODEL = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"


@torch.inference_mode()
def encode(images, captions, model_id):
    model = CLIPModel.from_pretrained(model_id).eval()
    processor = CLIPImageProcessor.from_pretrained(model_id)
    tokenizer = CLIPTokenizerFast.from_pretrained(model_id)
    chunks = []
    for i in range(0, len(images), 32):
        pixels = processor(images=images[i : i + 32], return_tensors="pt")
        tokens = tokenizer(
            captions[i : i + 32],
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        out = model(**pixels, **tokens)
        image, text = out.image_embeds, out.text_embeds
        chunks.append(torch.cat([image, text, (image * text).sum(1, keepdim=True)], 1))
    return torch.cat(chunks).numpy()


def simulate(labels, caption_labels, n=50000):
    rng = np.random.default_rng(43)
    uid = rng.integers(0, 3000, n)
    segment = rng.integers(0, 10, 3000)[uid]
    ad = rng.integers(0, len(labels), n)
    relevant = segment == labels[ad]
    matched = labels[ad] == caption_labels[ad]
    click = rng.random(n) < (0.05 + 0.32 * relevant + 0.13 * matched)
    conversion = click & (rng.random(n) < (0.07 + 0.22 * relevant + 0.15 * matched))
    return pd.DataFrame(
        dict(
            uid=uid,
            timestamp=np.arange(n),
            campaign=ad,
            segment=segment,
            click=click.astype(int),
            conversion=conversion.astype(int),
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    df = pd.read_parquet(sys.argv[1]).iloc[:500]
    labels = df.label.to_numpy()
    captions = (labels + np.arange(len(labels)) % 2) % 10
    images = [Image.open(io.BytesIO(row["bytes"])).convert("RGB") for row in df.img]
    features = encode(
        images,
        ["a photo of a " + LABELS[i] for i in captions],
        sys.argv[2] if len(sys.argv) > 2 else MODEL,
    )
    print(
        "Mean cosine (match, mismatch)",
        features[::2, -1].mean(),
        features[1::2, -1].mean(),
    )
    run(simulate(labels, captions), ["campaign", "segment"], "creative.json", features)
