"""Apple Vision OCR engine wrapping VNRecognizeTextRequest."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import Vision
from Foundation import NSMakeRange

from .io_utils import (
    topleft_roi_to_vision,
    vision_box_to_norm_topleft,
    vision_box_to_pixels,
)

_WORD_RE = re.compile(r"\S+")


@dataclass
class WordBox:
    text: str
    bbox_px: tuple[int, int, int, int]
    bbox_norm: tuple[float, float, float, float]


@dataclass
class TextLine:
    text: str
    confidence: float
    bbox_px: tuple[int, int, int, int]
    bbox_norm: tuple[float, float, float, float]
    words: list[WordBox] = field(default_factory=list)


@dataclass
class OcrResult:
    width: int
    height: int
    text: str
    lines: list[TextLine]

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "text": self.text,
            "lines": [
                {
                    "text": ln.text,
                    "confidence": ln.confidence,
                    "bbox_px": list(ln.bbox_px),
                    "bbox_norm": list(ln.bbox_norm),
                    **(
                        {
                            "words": [
                                {
                                    "text": w.text,
                                    "bbox_px": list(w.bbox_px),
                                    "bbox_norm": list(w.bbox_norm),
                                }
                                for w in ln.words
                            ]
                        }
                        if ln.words
                        else {}
                    ),
                }
                for ln in self.lines
            ],
        }


def run_ocr(
    cg_image,
    size: tuple[int, int],
    *,
    fast: bool = False,
    language_correction: bool = True,
    custom_words: list[str] | None = None,
    languages: list[str] | None = None,
    roi: tuple[float, float, float, float] | None = None,
    word_boxes: bool = False,
) -> OcrResult:
    """Run VNRecognizeTextRequest on a CGImage and return structured text & boxes."""
    w, h = size
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(
        Vision.VNRequestTextRecognitionLevelFast
        if fast
        else Vision.VNRequestTextRecognitionLevelAccurate
    )
    req.setUsesLanguageCorrection_(bool(language_correction))

    if custom_words:
        req.setCustomWords_(list(custom_words))

    if languages:
        req.setRecognitionLanguages_(list(languages))
    elif hasattr(req, "setAutomaticallyDetectsLanguage_"):
        req.setAutomaticallyDetectsLanguage_(True)

    if roi is not None:
        req.setRegionOfInterest_(topleft_roi_to_vision(roi))

    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, {})
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"Vision OCR failed: {err}")

    lines: list[TextLine] = []
    for obs in req.results() or []:
        candidates = obs.topCandidates_(1)
        if not candidates:
            continue
        cand = candidates[0]
        text = str(cand.string())
        conf = round(float(cand.confidence()), 4)
        bbox = obs.boundingBox()
        px_box = vision_box_to_pixels(bbox, w, h)
        norm_box = vision_box_to_norm_topleft(bbox)

        words: list[WordBox] = []
        if word_boxes:
            for m in _WORD_RE.finditer(text):
                ns_range = NSMakeRange(m.start(), m.end() - m.start())
                rect_obs, box_err = cand.boundingBoxForRange_error_(ns_range, None)
                if rect_obs is not None and box_err is None:
                    wb = rect_obs.boundingBox()
                    words.append(
                        WordBox(
                            text=m.group(0),
                            bbox_px=vision_box_to_pixels(wb, w, h),
                            bbox_norm=vision_box_to_norm_topleft(wb),
                        )
                    )

        lines.append(
            TextLine(
                text=text,
                confidence=conf,
                bbox_px=px_box,
                bbox_norm=norm_box,
                words=words,
            )
        )

    # Sort top-to-bottom, then left-to-right for stable reading order
    lines.sort(key=lambda ln: (ln.bbox_px[1], ln.bbox_px[0]))
    full_text = "\n".join(ln.text for ln in lines)
    return OcrResult(width=w, height=h, text=full_text, lines=lines)
