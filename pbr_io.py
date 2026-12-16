"""Parallel lossless PNG export. Height is full range, unsigned 16 bit."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch


def save_maps(folder, color, normal, roughness, height, ao, anisotropy=None):
    def encode(name, a):
        if a.ndim == 3:
            a = a[:, :, ::-1].copy()
        path = folder / (name + ".png")
        if not cv2.imwrite(str(path), a, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(path)

    color = torch.where(color <= .0031308, 12.92*color,
                        1.055*color.clamp_min(0).pow(1/2.4)-.055)
    maps = dict(basecolor=color, normalGL=normal, roughness=roughness,
                height16=height, ao=ao, anisotropy=anisotropy)
    with ThreadPoolExecutor(6) as pool:
        writes = []
        for name, field in maps.items():
            if field is None:
                continue
            if name == 'height16':
                arr = (field.clamp(0, 1)*65535+.5).int().cpu().numpy().astype(np.uint16)
            else:
                arr = (field.clamp(0, 1)*255+.5).byte().cpu().numpy()
            writes.append(pool.submit(encode, name, arr))
        for job in writes:
            job.result()
