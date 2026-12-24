"""Single-pass aesthetic, utility, blur, and exposure scoring via Apple Vision."""

from __future__ import annotations

from dataclasses import dataclass

import Vision


@dataclass
class ImageScore:
    path: str
    width: int
    height: int
    aesthetic_score: float | None
    is_utility: bool | None
    blur_score: float | None
    exposure_score: float | None

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "aesthetic_score": (
                round(self.aesthetic_score, 4) if self.aesthetic_score is not None else None
            ),
            "is_utility": self.is_utility,
            "blur_score": round(self.blur_score, 4) if self.blur_score is not None else None,
            "exposure_score": (
                round(self.exposure_score, 4) if self.exposure_score is not None else None
            ),
        }


def score_image(cg_image, path: str, size: tuple[int, int]) -> ImageScore:
    """Compute aesthetic, blur, and exposure scores in a single batched Vision pass."""
    w, h = size
    requests = []

    aes_req = (
        Vision.VNCalculateImageAestheticsScoresRequest.alloc().init()
        if hasattr(Vision, "VNCalculateImageAestheticsScoresRequest")
        else None
    )
    blur_req = (
        Vision.VNImageBlurScoreRequest.alloc().init()
        if hasattr(Vision, "VNImageBlurScoreRequest")
        else None
    )
    exp_req = (
        Vision.VNImageExposureScoreRequest.alloc().init()
        if hasattr(Vision, "VNImageExposureScoreRequest")
        else None
    )

    for r in (aes_req, blur_req, exp_req):
        if r is not None:
            requests.append(r)

    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, {})
    ok, err = handler.performRequests_error_(requests, None)
    if not ok:
        raise RuntimeError(f"Vision scoring failed: {err}")

    aesthetic_score: float | None = None
    is_utility: bool | None = None
    if aes_req is not None and aes_req.results():
        r0 = aes_req.results()[0]
        aesthetic_score = float(r0.overallScore())
        is_utility = bool(r0.isUtility())

    blur_score: float | None = None
    if blur_req is not None and blur_req.results():
        blur_score = float(blur_req.results()[0].blurScore())

    exposure_score: float | None = None
    if exp_req is not None and exp_req.results():
        exposure_score = float(exp_req.results()[0].exposureScore())

    return ImageScore(
        path=path,
        width=w,
        height=h,
        aesthetic_score=aesthetic_score,
        is_utility=is_utility,
        blur_score=blur_score,
        exposure_score=exposure_score,
    )
