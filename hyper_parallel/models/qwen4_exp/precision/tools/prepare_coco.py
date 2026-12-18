# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Pair COCO128 photos with Karpathy COCO captions for the cropped 4096-token model."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image

PREFIX = [4095, 4092, 4090, 4090, 4090, 4090, 4093]
LENGTH = 128


def _encode(caption):
    # Reserve 0 for padding. Byte values never collide with the model's media IDs.
    text = caption.strip().encode("utf-8")
    if not text or len(text) > LENGTH - len(PREFIX) - 1:
        return None
    return PREFIX + [value + 1 for value in text] + [4095]


def _photos(archive):
    photos = {}
    for name in sorted(archive.namelist()):
        if name.endswith(".jpg") and Path(name).stem.isdecimal():
            with archive.open(name) as source, Image.open(source) as image:
                rgb = image.convert("RGB").resize((64, 64), Image.Resampling.BICUBIC)
                photos[int(Path(name).stem)] = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
    if len(photos) != 128:
        raise ValueError(f"Expected 128 distinct COCO images, found {len(photos)}")
    return photos


def _dataset(photos, annotations, steps):
    image_ids = sorted(photos)
    captions = {item["cocoid"]: item["sentences"] for item in annotations if item["cocoid"] in photos}
    sequences, indices = [], []
    for index, image_id in enumerate(image_ids):
        for sentence in captions[image_id]:
            sequence = _encode(sentence["raw"])
            if sequence:
                sequences.append(torch.tensor(sequence))
                indices.append(index)
    if len(set(indices)) != len(photos):
        raise ValueError("Missing captions")
    ids = torch.zeros(len(indices), LENGTH, dtype=torch.long)
    for row, sequence in zip(ids, sequences, strict=True):
        row[:len(sequence)] = sequence
    labels = ids.masked_fill(ids == 0, -100)
    labels[:, :len(PREFIX)] = -100
    generator = torch.Generator().manual_seed(20261214)
    epochs = (4 * steps + len(indices) - 1) // len(indices)
    order = torch.cat([torch.randperm(len(indices), generator=generator) for _ in range(epochs)])
    targets = labels[order[:4 * steps]].ne(-100).sum()
    print(f"images={len(photos)} captions={len(indices)} steps={steps} targets={targets}")
    return {
        "input_ids": ids, "labels": labels, "indices": torch.tensor(indices),
        "images": torch.stack([photos[key] for key in image_ids]).view(-1, 64, 64, 3),
        "order": order[:4 * steps].view(steps, 4),
    }


def main() -> None:
    """Write an offline, deterministic tensor file without extracting the archives."""
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, default=500)
    args = parser.parse_args()
    with ZipFile(args.directory / "coco128.zip") as archive:
        photos = _photos(archive)
    with ZipFile(args.directory / "caption_datasets.zip") as archive:
        annotations = json.loads(archive.read("dataset_coco.json"))["images"]
    output = args.directory / "coco.pt"
    with output.open("xb") as stream:
        torch.save(_dataset(photos, annotations, args.steps), stream)
    print("sha256", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
