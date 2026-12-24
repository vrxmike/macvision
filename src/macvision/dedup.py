"""Perceptual near-duplicate detection using VNGenerateImageFeaturePrintRequest."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import Callable

import objc
import Vision

from .io_utils import load_image_cgimage


@dataclass
class DuplicateMember:
    path: str
    distance: float
    width: int
    height: int
    size_bytes: int


@dataclass
class DuplicateGroup:
    keep: DuplicateMember
    duplicates: list[DuplicateMember]

    def to_dict(self) -> dict:
        return {
            "keep": {
                "path": self.keep.path,
                "width": self.keep.width,
                "height": self.keep.height,
                "size_bytes": self.keep.size_bytes,
            },
            "duplicates": [
                {
                    "path": d.path,
                    "distance": round(d.distance, 5),
                    "width": d.width,
                    "height": d.height,
                    "size_bytes": d.size_bytes,
                }
                for d in self.duplicates
            ],
        }


@dataclass
class DedupReport:
    total_images: int
    unique_count: int
    duplicate_count: int
    threshold: float
    groups: list[DuplicateGroup]

    def to_dict(self) -> dict:
        return {
            "total_images": self.total_images,
            "unique_count": self.unique_count,
            "duplicate_count": self.duplicate_count,
            "threshold": self.threshold,
            "groups": [g.to_dict() for g in self.groups],
        }


def compute_feature_print(cg_image) -> tuple[float, ...]:
    """Compute a unit-normalized 768-D Apple Vision feature print vector for a CGImage."""
    req = Vision.VNGenerateImageFeaturePrintRequest.alloc().init()
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, {})
    ok, err = handler.performRequests_error_([req], None)
    if not ok or not req.results():
        raise RuntimeError(f"Feature print computation failed: {err}")
    obs = req.results()[0]
    count = int(obs.elementCount())
    raw = bytes(obs.data())
    vec = struct.unpack(f"{count}f", raw)
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0.0:
        return tuple(x / norm for x in vec)
    return vec


def feature_print_distance(fp_a: tuple[float, ...], fp_b: tuple[float, ...]) -> float:
    """Compute cosine perceptual distance (0.0 = identical, ~1.0 = unrelated)."""
    dot = sum(a * b for a, b in zip(fp_a, fp_b))
    return max(0.0, float(1.0 - dot))


def find_duplicate_groups(
    paths: list[Path],
    *,
    threshold: float = 0.25,
    on_progress: Callable[[int, int, Path], None] | None = None,
) -> DedupReport:
    """Cluster near-duplicate images under a perceptual distance threshold."""
    n = len(paths)
    fps: list[object] = []
    meta: list[tuple[int, int, int]] = []  # (width, height, size_bytes)

    for idx, p in enumerate(paths):
        with objc.autorelease_pool():
            cg, (w, h) = load_image_cgimage(p)
            fp = compute_feature_print(cg)
            fps.append(fp)
            meta.append((w, h, p.stat().st_size))
        if on_progress:
            on_progress(idx + 1, n, p)

    # Union-Find for connected duplicate clusters
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pair_dist: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            d = feature_print_distance(fps[i], fps[j])
            if d <= threshold:
                union(i, j)
                pair_dist[(i, j)] = d
                pair_dist[(j, i)] = d

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)

    groups: list[DuplicateGroup] = []
    total_dupes = 0

    for members in clusters.values():
        if len(members) < 2:
            continue
        # Pick highest resolution, then largest file size, then earliest path as canonical keep
        members.sort(
            key=lambda i: (-(meta[i][0] * meta[i][1]), -meta[i][2], str(paths[i]))
        )
        keep_idx = members[0]
        kw, kh, ks = meta[keep_idx]
        keep = DuplicateMember(
            path=str(paths[keep_idx]),
            distance=0.0,
            width=kw,
            height=kh,
            size_bytes=ks,
        )

        dupes: list[DuplicateMember] = []
        for idx in members[1:]:
            d = pair_dist.get((keep_idx, idx))
            if d is None:
                d = feature_print_distance(fps[keep_idx], fps[idx])
            dw, dh, ds = meta[idx]
            dupes.append(
                DuplicateMember(
                    path=str(paths[idx]),
                    distance=d,
                    width=dw,
                    height=dh,
                    size_bytes=ds,
                )
            )
        dupes.sort(key=lambda m: m.distance)
        total_dupes += len(dupes)
        groups.append(DuplicateGroup(keep=keep, duplicates=dupes))

    groups.sort(key=lambda g: g.keep.path)
    return DedupReport(
        total_images=n,
        unique_count=n - total_dupes,
        duplicate_count=total_dupes,
        threshold=threshold,
        groups=groups,
    )
