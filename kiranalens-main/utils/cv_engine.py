"""
utils/cv_engine.py
Computer Vision feature extraction for KiranaLens.
Uses YOLOv8 for object detection. Falls back to heuristic analysis
when model is not loaded (for demo environments).
"""

import numpy as np
from PIL import Image
import io
import random


# ── Product price band mapping (₹ per unit) ───────────────────────────────────
PRICE_BANDS = {
    "bottle":      45,
    "can":         35,
    "box":         120,
    "packet":      25,
    "jar":         180,
    "bag":         60,
    "carton":      340,
    "sachet":      5,
    "tin":         95,
    "pouch":       30,
}

CATEGORY_MAP = {
    "bottle":  "Beverages",
    "can":     "Beverages",
    "box":     "FMCG",
    "packet":  "Staples",
    "jar":     "FMCG",
    "bag":     "Staples",
    "carton":  "Bulk",
    "sachet":  "Personal Care",
    "tin":     "Preserved Foods",
    "pouch":   "Snacks",
}


def load_yolo():
    """Load YOLOv8 nano model — lightweight, fast for demo."""
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")
        return model
    except Exception:
        return None


def analyse_brightness(image: Image.Image) -> float:
    """Estimate image brightness (0-1). Low brightness = poor quality."""
    gray = np.array(image.convert("L"), dtype=float)
    return float(np.mean(gray) / 255.0)


def estimate_shelf_density(image: Image.Image, yolo_model=None) -> dict:
    """
    Estimate Shelf Density Index (SDI).
    With YOLO: use detected bounding box coverage.
    Without YOLO: use pixel variance heuristic (texture = filled shelves).
    """
    img_array = np.array(image.convert("RGB"))
    h, w = img_array.shape[:2]
    total_pixels = h * w

    if yolo_model is not None:
        try:
            results = yolo_model(image, verbose=False)
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                covered = 0
                for box in boxes.xyxy:
                    x1, y1, x2, y2 = box.cpu().numpy()
                    covered += (x2 - x1) * (y2 - y1)
                sdi = min(float(covered / total_pixels) * 3.5, 1.0)
            else:
                sdi = 0.2
        except Exception:
            sdi = _heuristic_sdi(img_array)
    else:
        sdi = _heuristic_sdi(img_array)

    return {
        "sdi": round(sdi, 3),
        "interpretation": _sdi_label(sdi),
        "working_capital_proxy": _working_capital(sdi),
    }


def _heuristic_sdi(img_array: np.ndarray) -> float:
    """
    Heuristic SDI: high texture variance in image = lots of products visible.
    Low variance = empty/plain walls.
    """
    gray = np.mean(img_array, axis=2)
    # Local variance across 16x16 patches
    patch_variances = []
    h, w = gray.shape
    ps = 16
    for i in range(0, h - ps, ps):
        for j in range(0, w - ps, ps):
            patch = gray[i:i+ps, j:j+ps]
            patch_variances.append(np.var(patch))
    mean_var = np.mean(patch_variances) if patch_variances else 0
    # Normalize: 0 var = 0 SDI, ~2000 var = 1.0 SDI
    sdi = min(float(mean_var) / 2000.0, 1.0)
    return round(sdi, 3)


def _sdi_label(sdi: float) -> str:
    if sdi >= 0.75: return "High — well-stocked, high working capital deployed"
    if sdi >= 0.50: return "Medium — adequately stocked"
    if sdi >= 0.30: return "Low — partially stocked"
    return "Very Low — sparse inventory, likely slow-moving stock"


def _working_capital(sdi: float) -> str:
    wc = sdi * 200000  # Max ~₹2L working capital
    return f"₹{int(wc):,}"


def estimate_sku_diversity(image: Image.Image, yolo_model=None) -> dict:
    """
    Estimate SKU Diversity Score.
    With YOLO: count distinct detected class labels.
    Without YOLO: use color histogram diversity (more distinct colors = more product types).
    """
    if yolo_model is not None:
        try:
            results = yolo_model(image, verbose=False)
            boxes = results[0].boxes
            names = results[0].names
            if boxes is not None and len(boxes) > 0:
                classes = set(boxes.cls.cpu().numpy().astype(int).tolist())
                categories = set(
                    CATEGORY_MAP.get(names.get(c, ""), "Other") for c in classes
                )
                score = min(len(categories) / 8.0, 1.0)
                detected = [names.get(c, "Unknown") for c in classes]
            else:
                score, detected, categories = 0.3, [], set()
        except Exception:
            score, detected, categories = _heuristic_sku(image)
    else:
        score, detected, categories = _heuristic_sku(image)

    return {
        "score": round(score, 3),
        "categories": list(categories) if isinstance(categories, set) else categories,
        "detected_items": detected,
        "interpretation": _sku_label(score),
    }


def _heuristic_sku(image: Image.Image):
    """Color-based SKU diversity: distinct dominant color clusters ≈ product variety."""
    img_small = image.resize((64, 64)).convert("RGB")
    arr = np.array(img_small).reshape(-1, 3)
    # Quantize colors into 8-bin histogram per channel
    hist, _ = np.histogramdd(arr, bins=8, range=[(0,255)]*3)
    # Count non-zero bins = color diversity
    diversity = float(np.count_nonzero(hist)) / hist.size
    score = round(min(diversity * 4.0, 1.0), 3)
    # Mock categories proportional to score
    all_cats = ["Staples", "Beverages", "FMCG", "Snacks", "Personal Care",
                "Preserved Foods", "Tobacco", "Bulk"]
    n = max(1, int(score * len(all_cats)))
    cats = all_cats[:n]
    return score, [], set(cats)


def _sku_label(score: float) -> str:
    if score >= 0.75: return "Excellent diversity — strong footfall capture across categories"
    if score >= 0.50: return "Good diversity — multiple category presence"
    if score >= 0.30: return "Moderate — limited category range"
    return "Low diversity — single-category or very narrow range"


def estimate_inventory_value(image: Image.Image, sdi: float, sku_score: float) -> dict:
    """
    Estimate total visible inventory value in ₹.
    Formula: Store size estimate × SDI × avg price per unit × SKU mix factor
    """
    img_array = np.array(image)
    h, w = img_array.shape[:2]
    # Estimate number of shelf slots from image size and density
    slots_per_row = max(4, int(w / 80))
    rows = max(2, int(h / 100))
    total_slots = slots_per_row * rows
    filled_slots = int(total_slots * sdi)

    # Weighted avg price from SKU diversity
    avg_price = 30 + (sku_score * 120)  # ₹30 base, up to ₹150 for diverse stores
    inventory_value = filled_slots * avg_price

    # Fast-moving vs slow-moving split
    fast_pct = 0.4 + (sdi * 0.3)
    slow_pct = 1.0 - fast_pct

    return {
        "total_value": int(inventory_value),
        "total_value_fmt": f"₹{int(inventory_value):,}",
        "fast_moving": f"₹{int(inventory_value * fast_pct):,}",
        "slow_moving": f"₹{int(inventory_value * slow_pct):,}",
        "filled_slots": filled_slots,
        "avg_unit_price": f"₹{int(avg_price)}",
    }


def detect_refill_signal(images: list) -> dict:
    """
    Refill signal: compare SDI across multiple images.
    Partially empty = recent demand. Variance across images = natural stock flow.
    """
    if len(images) < 2:
        return {
            "signal": "UNKNOWN",
            "interpretation": "Need 2+ images for refill analysis",
            "score": 0.5,
        }

    sdis = [_heuristic_sdi(np.array(img.convert("RGB"))) for img in images]
    variance = float(np.var(sdis))
    mean_sdi = float(np.mean(sdis))

    # Partially empty (0.3-0.6) with some variance = active selling
    if 0.3 <= mean_sdi <= 0.65 and variance > 0.01:
        signal, score = "ACTIVE_DEMAND", 0.8
        interp = "Partially empty shelves with natural variance — recent sales activity detected"
    elif mean_sdi > 0.85 and variance < 0.005:
        signal, score = "OVERSTOCKED", 0.3
        interp = "Uniformly full shelves — possible inspection-day restocking or slow turnover"
    elif mean_sdi < 0.25:
        signal, score = "UNDERSTOCKED", 0.4
        interp = "Low stock levels across images — low-revenue or recently depleted store"
    else:
        signal, score = "NORMAL", 0.6
        interp = "Normal stock patterns — no anomaly detected"

    return {
        "signal": signal,
        "interpretation": interp,
        "score": round(score, 3),
        "sdi_across_images": [round(s, 3) for s in sdis],
        "variance": round(variance, 4),
    }


def multi_image_consistency_check(images: list) -> dict:
    """
    Cross-validate all images for internal consistency.
    Flags if SDI varies too wildly (selective photography fraud).
    """
    if len(images) < 2:
        return {"passed": True, "flags": [], "score": 1.0}

    sdis = [_heuristic_sdi(np.array(img.convert("RGB"))) for img in images]
    max_diff = float(max(sdis) - min(sdis))
    flags = []

    if max_diff > 0.45:
        flags.append("high_sdi_variance — possible selective photography")
    if max(sdis) > 0.90:
        flags.append("suspicious_peak_density — one image unusually full")

    brightness = [analyse_brightness(img) for img in images]
    if max(brightness) - min(brightness) > 0.35:
        flags.append("lighting_inconsistency — varied lighting conditions")

    score = max(0.0, 1.0 - (len(flags) * 0.25) - (max_diff * 0.3))

    return {
        "passed": len(flags) == 0,
        "flags": flags,
        "score": round(score, 3),
        "sdi_range": [round(min(sdis), 3), round(max(sdis), 3)],
    }


def run_cv_pipeline(images: list) -> dict:
    """
    Master CV pipeline. Accepts list of PIL Images.
    Returns complete feature vector for fusion model.
    """
    if not images:
        return {}

    yolo = load_yolo()
    primary = images[0]

    sdi_result = estimate_shelf_density(primary, yolo)
    sku_result = estimate_sku_diversity(primary, yolo)
    inv_result = estimate_inventory_value(primary, sdi_result["sdi"], sku_result["score"])
    refill_result = detect_refill_signal(images)
    consistency = multi_image_consistency_check(images)

    return {
        "shelf_density": sdi_result,
        "sku_diversity": sku_result,
        "inventory": inv_result,
        "refill_signal": refill_result,
        "consistency": consistency,
        "image_count": len(images),
        "yolo_available": yolo is not None,
    }
