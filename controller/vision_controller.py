import hashlib
import json
import math
import os
from numbers import Integral, Real

import cv2
import numpy as np

from model.cnn_model import (
    ensure_project_directories,
    estimate_choice_from_mask,
    estimate_digit_from_mask,
    estimate_written_total_from_masks,
    extract_hog_features,
    get_dataset_summary,
    load_trained_models,
    ml_backend_status,
    run_training_pipeline,
)
from model.excel_model import build_excel_workbook

try:
    import pymupdf
except ImportError:
    pymupdf = None

DEFAULT_LAYOUT = {
    "part_a_x": (0.195, 0.370),
    "choice_x": (0.370, 0.448),
    "sub_mark_x": (0.448, 0.580),
    "grid_y": (0.425, 0.685),
    "written_total_x": (0.595, 0.890),
    "written_total_y": (0.430, 0.670),
}
LAYOUT_CONFIG_PATH = os.path.join("config", "roi_layout.json")


def iter_pdf_pages(pdf_bytes, scale=2.0):
    """Yield rendered BGR pages one at a time and close the local PDF afterward."""
    if not isinstance(pdf_bytes, (bytes, bytearray, memoryview)) or not pdf_bytes:
        raise ValueError("The uploaded PDF is empty or does not contain byte data.")
    if not isinstance(scale, Real) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("PDF render scale must be a positive finite number.")
    if pymupdf is None:
        raise RuntimeError(
            "PDF rendering is unavailable because PyMuPDF is not installed. "
            "To remain offline, place a compatible wheel in .\\wheels and run "
            "'python -m pip install --no-index --find-links .\\wheels PyMuPDF'. "
            "Alternatively, render the PDF pages to PNG locally and upload those images."
        )

    document = None
    try:
        document = pymupdf.open(stream=bytes(pdf_bytes), filetype="pdf")
        if document.needs_pass:
            raise ValueError("The uploaded PDF is password-protected.")
        if document.page_count == 0:
            raise ValueError("The uploaded PDF contains no pages.")
        for page_index in range(document.page_count):
            page = document.load_page(page_index)
            max_dim = max(float(page.rect.width), float(page.rect.height), 1.0)
            eff_scale = min(float(scale), 2000.0 / max_dim)
            matrix = pymupdf.Matrix(eff_scale, eff_scale)
            pixmap = page.get_pixmap(
                matrix=matrix, colorspace=pymupdf.csRGB, alpha=False
            )
            rgb = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                pixmap.height, pixmap.width, 3
            )
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            yield image
            del image, rgb, pixmap, page
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not render the uploaded PDF: {exc}") from exc
    finally:
        if document is not None:
            document.close()


def pdf_bytes_to_image_paths(pdf_bytes, save_dir="data/raw_sheets", scale=2.0):
    """Render a PDF sequentially to disk and return stable page paths."""
    if not save_dir:
        raise ValueError("A save directory is required for page-by-page PDF rendering.")
    os.makedirs(save_dir, exist_ok=True)
    digest = hashlib.sha256(bytes(pdf_bytes)).hexdigest()[:12]
    paths = []
    for page_index, image in enumerate(iter_pdf_pages(pdf_bytes, scale=scale), start=1):
        output_path = os.path.join(save_dir, f"pdf_{digest}_page_{page_index:03d}.png")
        if not cv2.imwrite(output_path, image):
            raise OSError(f"Could not save rendered PDF page to '{output_path}'.")
        paths.append(output_path)
        del image
    return paths


def pdf_bytes_to_images(pdf_bytes, save_dir="data/raw_sheets", scale=2.0):
    """Render a PDF's pages to local PNGs and return their BGR image arrays."""
    if save_dir:
        paths = pdf_bytes_to_image_paths(pdf_bytes, save_dir=save_dir, scale=scale)
        images = []
        for path in paths:
            image = cv2.imread(path, cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"Could not read rendered PDF page '{path}'.")
            images.append(image)
        return images
    return list(iter_pdf_pages(pdf_bytes, scale=scale))


def uploaded_file_to_image_paths(file_bytes, filename, save_dir="data/raw_sheets"):
    """Persist an uploaded image or every PDF page and return their unique paths."""
    suffix = os.path.splitext(filename)[1].lower()
    if suffix == ".pdf":
        return pdf_bytes_to_image_paths(file_bytes, save_dir=save_dir)
    if suffix not in (".jpg", ".jpeg", ".png"):
        raise ValueError(f"Unsupported upload type: '{suffix or 'unknown'}'.")
    if not file_bytes:
        raise ValueError(f"Uploaded image '{filename}' is empty.")
    image = cv2.imdecode(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode uploaded image '{filename}'.")
    os.makedirs(save_dir, exist_ok=True)
    digest = hashlib.sha256(bytes(file_bytes)).hexdigest()[:12]
    path = os.path.join(save_dir, f"image_{digest}.png")
    if not os.path.isfile(path) and not cv2.imwrite(path, image):
        raise OSError(f"Could not save uploaded image to '{path}'.")
    return [path]


def pdf_renderer_available():
    return pymupdf is not None


def uploaded_file_to_images(file_bytes, filename, save_dir="data/raw_sheets"):
    """Decode an uploaded image or render an uploaded PDF to BGR page images."""
    suffix = os.path.splitext(filename)[1].lower()
    if suffix == ".pdf":
        return pdf_bytes_to_images(file_bytes, save_dir=save_dir)
    if suffix not in (".jpg", ".jpeg", ".png"):
        raise ValueError(f"Unsupported upload type: '{suffix or 'unknown'}'.")
    image = cv2.imdecode(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode uploaded image '{filename}'.")
    return [image]


def _cluster_1d(values, tol):
    if not values:
        return []
    ordered = sorted(values)
    groups = [[ordered[0]]]
    for value in ordered[1:]:
        if value - groups[-1][-1] <= tol:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [float(np.mean(group)) for group in groups]


def _clamp_pair(lo, hi, min_span=0.02):
    lo = float(max(0.0, min(1.0 - min_span, lo)))
    hi = float(max(lo + min_span, min(1.0, hi)))
    return (round(lo, 4), round(hi, 4))


def load_layout_config():
    if not os.path.isfile(LAYOUT_CONFIG_PATH):
        return {key: tuple(value) for key, value in DEFAULT_LAYOUT.items()}
    with open(LAYOUT_CONFIG_PATH, "r", encoding="utf-8") as file:
        saved = json.load(file)
    if not isinstance(saved, dict):
        raise ValueError(f"ROI layout in '{LAYOUT_CONFIG_PATH}' must be a JSON object.")
    layout = {}
    for key, default in DEFAULT_LAYOUT.items():
        value = saved.get(key, default)
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"ROI layout entry '{key}' must contain two normalized coordinates.")
        layout[key] = _clamp_pair(float(value[0]), float(value[1]))
    return layout


def save_layout_config(layout):
    normalized = {
        key: list(_clamp_pair(*layout.get(key, DEFAULT_LAYOUT[key])))
        for key in DEFAULT_LAYOUT
    }
    os.makedirs(os.path.dirname(LAYOUT_CONFIG_PATH), exist_ok=True)
    with open(LAYOUT_CONFIG_PATH, "w", encoding="utf-8") as file:
        json.dump(normalized, file, indent=2)
    return LAYOUT_CONFIG_PATH


def _detect_table_geometry(img_bgr):
    """Deskew a KEC front page and detect its printed examiner-table bounds."""
    orig_h, orig_w = img_bgr.shape[:2]
    det_scale = min(1.0, 1200.0 / float(max(orig_h, orig_w, 1)))
    work = (
        cv2.resize(img_bgr, (int(orig_w * det_scale), int(orig_h * det_scale)), interpolation=cv2.INTER_AREA)
        if det_scale < 1.0
        else img_bgr
    )
    height, width = work.shape[:2]
    blue, green, red = cv2.split(work)
    red_ink = (red.astype(np.int16) - blue.astype(np.int16)) > 15
    line_src = np.where(red_ink, 255, green).astype(np.uint8)
    bw = cv2.adaptiveThreshold(
        line_src, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 8
    )

    roi = bw[int(height * 0.25):, :]
    lines = cv2.HoughLinesP(
        roi, 1, np.pi / 360, threshold=100, minLineLength=max(40, width // 5), maxLineGap=25
    )
    angles = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx, dy = x2 - x1, y2 - y1
            if abs(dx) > width // 5 and abs(dy) < abs(dx) * 0.15:
                angles.append(float(np.degrees(np.arctan2(dy, dx))))
    med_angle = float(np.median(angles)) if angles else 0.0
    if 0.25 <= abs(med_angle) <= 8.0:
        matrix_work = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), med_angle, 1.0)
        bw_d = cv2.warpAffine(bw, matrix_work, (width, height))
        matrix_orig = cv2.getRotationMatrix2D((orig_w / 2.0, orig_h / 2.0), med_angle, 1.0)
        img_d = cv2.warpAffine(img_bgr, matrix_orig, (orig_w, orig_h), borderValue=(255, 255, 255))
    else:
        bw_d = bw
        img_d = img_bgr

    y_off = int(height * 0.25)
    v_roi = cv2.dilate(bw_d[y_off:, :], np.ones((3, 3), np.uint8))
    v_lines = cv2.HoughLinesP(
        v_roi, 1, np.pi / 180, threshold=80, minLineLength=max(30, int(height * 0.18)), maxLineGap=30
    )
    segs = []
    if v_lines is not None:
        for x1, y1, x2, y2 in v_lines.reshape(-1, 4):
            if abs(x2 - x1) < abs(y2 - y1) * 0.06 and abs(y2 - y1) > height * 0.18:
                yc1, yc2 = min(y1, y2) + y_off, max(y1, y2) + y_off
                xc = (x1 + x2) / 2.0
                if 0.04 * width <= xc <= 0.97 * width:
                    segs.append((xc / width, yc1 / height, yc2 / height))
    segs.sort()
    clusters = []
    for seg in segs:
        if not clusters or seg[0] - clusters[-1][-1][0] > 0.015:
            clusters.append([seg])
        else:
            clusters[-1].append(seg)
    cols = [
        (
            float(np.mean([s[0] for s in c])),
            float(min(s[1] for s in c)),
            float(max(s[2] for s in c)),
            sum(s[2] - s[1] for s in c),
        )
        for c in clusters
    ]

    def pick_best(lo, hi, default):
        cand = [c for c in cols if lo <= c[0] <= hi]
        if not cand:
            return default
        return max(cand, key=lambda c: c[3])[0]

    x_left = pick_best(0.05, 0.16, 0.115)
    x_right = pick_best(0.84, 0.96, 0.910)
    x_grand = pick_best(0.49, 0.65, DEFAULT_LAYOUT["sub_mark_x"][1])

    ab_target = x_left + 0.58 * (x_grand - x_left)
    ab_cands = [c for c in cols if abs(c[0] - ab_target) <= 0.055]
    x_ab = min(ab_cands, key=lambda c: abs(c[0] - ab_target))[0] if ab_cands else ab_target

    qno_target = x_left + 0.30 * (x_ab - x_left)
    qno_cands = [
        c for c in cols
        if x_left + 0.04 <= c[0] <= x_ab - 0.10 and abs(c[0] - qno_target) <= 0.045
    ]
    x_qno = min(qno_cands, key=lambda c: abs(c[0] - qno_target))[0] if qno_cands else qno_target

    sub_target = x_ab + 0.37 * (x_grand - x_ab)
    sub_cands = [
        c for c in cols
        if x_ab + 0.045 <= c[0] <= x_grand - 0.08 and abs(c[0] - sub_target) <= 0.04
    ]
    x_sub = min(sub_cands, key=lambda c: abs(c[0] - sub_target))[0] if sub_cands else sub_target

    pa1, pa2 = int(x_left * width), max(int(x_left * width) + 20, int(x_ab * width))
    part_a_bw = bw_d[y_off:, pa1:pa2]
    k_pa = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, (pa2 - pa1) // 7), 1))
    pa_horiz = cv2.morphologyEx(
        cv2.dilate(part_a_bw, np.ones((3, 3), np.uint8)), cv2.MORPH_OPEN, k_pa
    )
    pa_cov = (pa_horiz > 0).mean(axis=1) if pa_horiz.size else np.array([])
    pa_ys = [float(y + y_off) / height for y in np.where(pa_cov > 0.25)[0]]
    pa_lines = _cluster_1d(pa_ys, 0.009)

    best_seq = None
    best_score = -1.0
    cand_lines = [y for y in pa_lines if y >= 0.36]
    for idx in range(len(cand_lines)):
        for jdx in range(idx + 1, min(idx + 4, len(cand_lines))):
            dy = cand_lines[jdx] - cand_lines[idx]
            if not (0.018 <= dy <= 0.055):
                continue
            hits = []
            for k in range(12):
                target_y = cand_lines[idx] + k * dy
                near = [y for y in cand_lines if abs(y - target_y) <= 0.009]
                if near:
                    hits.append((k, min(near, key=lambda y: abs(y - target_y))))
            in_10 = [pt for pt in hits if pt[0] <= 10]
            if len(in_10) >= 6:
                has_prev = any(abs(y - (cand_lines[idx] - dy)) <= 0.009 for y in cand_lines)
                has_prev2 = any(abs(y - (cand_lines[idx] - 2 * dy)) <= 0.009 for y in cand_lines)
                score = len(in_10) * 10 - abs(dy - 0.026) * 50
                if any(pt[0] == 11 for pt in hits):
                    score += 5
                if has_prev:
                    score -= 10
                if has_prev2:
                    score -= 8
                if cand_lines[idx] < 0.395:
                    score -= 30
                if score > best_score:
                    best_score = score
                    best_seq = (cand_lines[idx], dy, hits)

    if best_seq is not None:
        y0, dy, hits = best_seq
        ks = np.array([pt[0] for pt in hits if pt[0] <= 10], dtype=np.float64)
        ys_fit = np.array([pt[1] for pt in hits if pt[0] <= 10], dtype=np.float64)
        if len(ks) >= 2:
            slope, intercept = np.polyfit(ks, ys_fit, 1)
            y_grid_top = float(intercept)
            y_grid_bot = float(intercept + 10.0 * slope)
        else:
            y_grid_top = y0
            y_grid_bot = y0 + 10.0 * dy
    else:
        y_grid_top, y_grid_bot = DEFAULT_LAYOUT["grid_y"]

    grid_h = max(0.15, y_grid_bot - y_grid_top)
    gt_pad = 0.04 * max(0.10, x_right - x_grand)
    detected = {
        "part_a_x": _clamp_pair(x_qno, x_ab),
        "choice_x": _clamp_pair(x_ab, x_sub),
        "sub_mark_x": _clamp_pair(x_sub, x_grand),
        "grid_y": _clamp_pair(y_grid_top, y_grid_bot),
        "written_total_x": _clamp_pair(x_grand + gt_pad, x_right - gt_pad),
        "written_total_y": _clamp_pair(y_grid_top + 0.02 * grid_h, y_grid_bot - 0.04 * grid_h),
    }
    return img_d, detected


def prepare_aligned_sheet(img_bgr, layout=None, auto_align=True):
    """Return (aligned_bgr, effective_layout) combining auto-alignment and slider offsets."""
    base = {k: tuple(v) for k, v in (layout or DEFAULT_LAYOUT).items()}
    if not auto_align:
        effective = {
            key: _clamp_pair(*base.get(key, DEFAULT_LAYOUT[key]))
            for key in DEFAULT_LAYOUT
        }
        return img_bgr, effective

    aligned_img, detected = _detect_table_geometry(img_bgr)
    effective = {}
    for key, def_pair in DEFAULT_LAYOUT.items():
        user_pair = base.get(key, def_pair)
        det_pair = detected[key]
        delta_lo = float(user_pair[0]) - float(def_pair[0])
        delta_hi = float(user_pair[1]) - float(def_pair[1])
        effective[key] = _clamp_pair(det_pair[0] + delta_lo, det_pair[1] + delta_hi)
    return aligned_img, effective


def _red_ink_binary(cell_bgr, threshold=18, margin_ratio=0.06):
    if cell_bgr is None or cell_bgr.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    height, width = cell_bgr.shape[:2]
    margin_y = int(height * margin_ratio)
    margin_x = int(width * margin_ratio)
    inner = cell_bgr[
        margin_y:max(margin_y + 1, height - margin_y),
        margin_x:max(margin_x + 1, width - margin_x),
    ]
    blue, green, red = cv2.split(inner.astype(np.float32))
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    red_hue = (hue <= 12) | (hue >= 168)
    hsv_red = red_hue & (saturation >= 35) & (value >= 55)
    red_dominance = (
        (red >= max(55, int(threshold) + 35))
        & ((red - np.maximum(green, blue)) >= int(threshold))
    )
    binary = np.where(hsv_red | red_dominance, 255, 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    clean = np.zeros_like(binary)
    for idx in range(1, count):
        if stats[idx, cv2.CC_STAT_AREA] >= 3:
            clean[labels == idx] = 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    return cv2.dilate(clean, kernel, iterations=1)


def _normalize_binary(binary):
    coords = cv2.findNonZero(binary)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    if coords is None:
        return canvas
    x, y, width, height = cv2.boundingRect(coords)
    crop = binary[y:y + height, x:x + width]
    scale = 20.0 / max(width, height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = cv2.resize(crop, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    x_offset, y_offset = (28 - resized_width) // 2, (28 - resized_height) // 2
    canvas[y_offset:y_offset + resized_height, x_offset:x_offset + resized_width] = resized
    return canvas


def extract_red_ink_mask(cell_bgr, threshold=18):
    """Isolate red/reddish-orange examiner ink and suppress printed table grid lines."""
    clean = _red_ink_binary(cell_bgr, threshold=threshold)
    if clean.size == 0:
        return np.zeros((28, 28), dtype=np.uint8), 0.0
    nonzero = int(np.count_nonzero(clean))
    ink_ratio = float(nonzero) / float(clean.size + 1e-6)
    if ink_ratio < 0.003 or nonzero < 8:
        return np.zeros((28, 28), dtype=np.uint8), ink_ratio
    return _normalize_binary(clean), ink_ratio


def _cell(img_bgr, x_range, y_range):
    height, width = img_bgr.shape[:2]
    x1, x2 = int(width * x_range[0]), int(width * x_range[1])
    y1, y2 = int(height * y_range[0]), int(height * y_range[1])
    return img_bgr[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]


def slice_cells_from_image(img_bgr, layout=None, red_threshold=18, auto_align=True):
    """Slice the 60-mark table, Part B/C choices, and independent written-total box."""
    aligned_img, eff_layout = prepare_aligned_sheet(img_bgr, layout=layout, auto_align=auto_align)
    height = aligned_img.shape[0]
    grid_y1, grid_y2 = eff_layout["grid_y"]
    grid_top, grid_bottom = int(height * grid_y1), int(height * grid_y2)
    row_height_a = (grid_bottom - grid_top) / 10.0
    row_height_long = (grid_bottom - grid_top) / 8.0
    cells = {}

    for question in range(1, 11):
        y1 = int(grid_top + (question - 1) * row_height_a)
        y2 = int(grid_top + question * row_height_a)
        raw = _cell(
            aligned_img, eff_layout["part_a_x"],
            (y1 / height, y2 / height),
        )
        mask, ratio = extract_red_ink_mask(raw, red_threshold)
        cells[f"Q{question}"] = {"raw": raw, "mask": mask, "ink_ratio": ratio, "type": "digit"}

    choice_x, score_x = eff_layout["choice_x"], eff_layout["sub_mark_x"]
    for question in range(11, 15):
        pair_index = question - 11
        pair_top = grid_top + pair_index * 2 * row_height_long
        pair_bottom = grid_top + (pair_index + 1) * 2 * row_height_long
        choice_raw = _cell(
            aligned_img, choice_x, (pair_top / height, pair_bottom / height)
        )
        choice_mask, choice_ratio = extract_red_ink_mask(choice_raw, red_threshold)
        cells[f"Q{question}_Choice"] = {
            "raw": choice_raw, "mask": choice_mask,
            "ink_ratio": choice_ratio, "type": "choice",
        }

        if question == 11:
            score_raw = _cell(
                aligned_img, score_x, (pair_top / height, pair_bottom / height)
            )
            score_mask, score_ratio = extract_red_ink_mask(score_raw, red_threshold)
            cells["Q11"] = {
                "raw": score_raw, "mask": score_mask,
                "ink_ratio": score_ratio, "type": "digit",
            }
            continue

        for sub_index, sub_label in enumerate(("i", "ii")):
            sub_top = grid_top + (pair_index * 2 + sub_index) * row_height_long
            sub_bottom = grid_top + (pair_index * 2 + sub_index + 1) * row_height_long
            score_raw = _cell(
                aligned_img, score_x, (sub_top / height, sub_bottom / height)
            )
            score_mask, score_ratio = extract_red_ink_mask(score_raw, red_threshold)
            cells[f"Q{question}_{sub_label}"] = {
                "raw": score_raw, "mask": score_mask,
                "ink_ratio": score_ratio, "type": "digit",
            }

    written_raw = _cell(
        aligned_img,
        eff_layout["written_total_x"],
        eff_layout["written_total_y"],
    )
    written_mask, written_ratio = extract_red_ink_mask(written_raw, red_threshold)
    cells["Written_Total"] = {
        "raw": written_raw, "mask": written_mask,
        "ink_ratio": written_ratio, "type": "written_total",
    }
    return cells


def draw_roi_overlay(img_bgr, layout=None, auto_align=True):
    """Draw aligned table score/choice regions and the separate written-total ROI."""
    aligned_img, eff_layout = prepare_aligned_sheet(img_bgr, layout=layout, auto_align=auto_align)
    overlay = aligned_img.copy()
    height, width = overlay.shape[:2]
    grid_top, grid_bottom = (int(height * value) for value in eff_layout["grid_y"])

    for key, color, label in (
        ("part_a_x", (0, 175, 0), "Part A"),
        ("choice_x", (0, 140, 255), "Choice"),
        ("sub_mark_x", (255, 100, 0), "Part B/C"),
    ):
        x1, x2 = (int(width * value) for value in eff_layout[key])
        cv2.rectangle(overlay, (x1, grid_top), (x2, grid_bottom), color, 3)
        cv2.putText(
            overlay, label, (x1 + 2, max(20, grid_top - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
        )

    wx1, wx2 = (int(width * value) for value in eff_layout["written_total_x"])
    wy1, wy2 = (int(height * value) for value in eff_layout["written_total_y"])
    cv2.rectangle(overlay, (wx1, wy1), (wx2, wy2), (0, 0, 255), 3)
    cv2.putText(
        overlay, "Written Total", (wx1 + 2, max(20, wy1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA,
    )
    return overlay


def _predict_label_with_confidence(mask, model, class_map, allowed_labels=None):
    if model is None or class_map is None:
        return None, 0.0
    features = extract_hog_features(mask)[np.newaxis, :]
    probs = model.predict_proba(features)[0]
    if allowed_labels is not None:
        allowed_set = set(allowed_labels)
        best_idx = None
        best_prob = -1.0
        for idx, prob in enumerate(probs):
            lbl = class_map.get(str(idx))
            if lbl in allowed_set and float(prob) > best_prob:
                best_prob = float(prob)
                best_idx = idx
        if best_idx is not None:
            return class_map.get(str(best_idx)), best_prob
    index = str(int(np.argmax(probs)))
    return class_map.get(index), float(np.max(probs))


def _digit_components(binary):
    if binary.size == 0:
        return []
    bh, bw = binary.shape[:2]
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    total_ink = max(1, int(np.count_nonzero(binary)))
    min_area = max(6, int(total_ink * 0.015))
    boxes = []
    for index in range(1, count):
        x, y, w, h, area = (int(stats[index, c]) for c in range(5))
        if area < min_area:
            continue
        # Drop large enclosing circles/rings around the Grand Total
        fill_ratio = area / float(max(1, w * h))
        if w > bw * 0.35 and h > bh * 0.30 and fill_ratio < 0.25:
            continue
        # Drop long thin fraction slashes or underlines
        if w > bw * 0.28 and h < bh * 0.14 and fill_ratio < 0.35:
            continue
        boxes.append((x, y, w, h))

    if not boxes:
        return []

    # If components split into an upper numerator band and a lower denominator (e.g. 46 / 60), keep upper band
    if len(boxes) >= 3:
        centers_y = sorted(y + h / 2.0 for _, y, _, h in boxes)
        gaps = [(centers_y[i + 1] - centers_y[i], i) for i in range(len(centers_y) - 1)]
        max_gap, split_idx = max(gaps)
        if max_gap > bh * 0.14:
            cutoff_y = (centers_y[split_idx] + centers_y[split_idx + 1]) / 2.0
            upper = [b for b in boxes if (b[1] + b[3] / 2.0) < cutoff_y]
            if 1 <= len(upper) <= 2:
                boxes = upper

    boxes.sort(key=lambda box: box[0])
    if len(boxes) == 1:
        x, y, width, height = boxes[0]
        if width > height * 1.25:
            projection = np.count_nonzero(binary[y:y + height, x:x + width], axis=0)
            lower, upper = int(width * 0.3), int(width * 0.7)
            if upper > lower:
                split = lower + int(np.argmin(projection[lower:upper]))
                if projection[split] <= max(1, int(height * 0.12)):
                    boxes = [(x, y, split, height), (x + split, y, width - split, height)]
    return boxes[:2]


def _cell_ink_geometry(raw_cell, threshold=18):
    """Return (aspect_ratio, vertical_center) of isolated red ink inside raw_cell."""
    binary = _red_ink_binary(raw_cell, threshold=threshold)
    if binary.size == 0:
        return 1.0, 0.5
    coords = cv2.findNonZero(binary)
    if coords is None:
        return 1.0, 0.5
    x, y, width, height = cv2.boundingRect(coords)
    aspect = width / float(max(1, height))
    v_center = (y + height / 2.0) / float(max(1, binary.shape[0]))
    return aspect, v_center


def recognize_written_total(raw_cell, model, class_map, threshold=18):
    """Read a 1- or 2-digit written total (0-60) from the independent examiner-total ROI."""
    binary = _red_ink_binary(raw_cell, threshold=threshold)
    boxes = _digit_components(binary)
    if not boxes:
        return None, 0.0
    if model is None or class_map is None:
        digit_items = []
        for x, y, width, height in boxes:
            component = binary[y:y + height, x:x + width]
            aspect = width / float(max(1, height))
            digit_items.append((_normalize_binary(component), aspect))
        return estimate_written_total_from_masks(digit_items), 0.0

    single_digits = [str(d) for d in range(10)]
    digits, confidences = [], []
    for x, y, width, height in boxes:
        component = binary[y:y + height, x:x + width]
        label, confidence = _predict_label_with_confidence(
            _normalize_binary(component), model, class_map, allowed_labels=single_digits
        )
        if label is None or not str(label).isdigit() or int(label) > 9:
            return None, 0.0
        digits.append(str(label))
        confidences.append(confidence)
    try:
        total = int("".join(digits))
        return (total if 0 <= total <= 60 else None), min(confidences, default=0.0)
    except ValueError:
        return None, 0.0


def _is_missing_value(value):
    if value is None or type(value).__name__ == "NAType":
        return True
    if isinstance(value, str) and value == "":
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        if np.isnan(value):
            return True
    except (TypeError, ValueError):
        pass
    return False


def _integer_value(record, field, errors, minimum, maximum, warnings=None):
    value = record.get(field, 0)
    if _is_missing_value(value):
        value = 0
    if isinstance(value, bool):
        errors.append(f"{field} must be an integer from {minimum} to {maximum}.")
        record[field] = 0
        return 0
    if isinstance(value, Integral):
        result = int(value)
    elif isinstance(value, Real) and math.isfinite(float(value)) and float(value).is_integer():
        result = int(value)
    elif isinstance(value, str) and value.strip().lstrip("-").isdigit():
        result = int(value.strip())
    else:
        errors.append(f"{field} must be an integer from {minimum} to {maximum}.")
        record[field] = 0
        return 0
    if result < minimum or result > maximum:
        clamped = max(minimum, min(maximum, result))
        if warnings is not None:
            warnings.append(f"{field} ({result}) clamped to {clamped} (limit {minimum}-{maximum}).")
        result = clamped
    record[field] = result
    return result


def recalculate_record(record):
    """Validate KEC question limits, clamp out-of-range marks, and recalculate totals."""
    updated = dict(record)
    errors = []
    warnings = []
    raw_manual = updated.get("Manual_Reviewed", False)
    manual_review = False if _is_missing_value(raw_manual) else bool(raw_manual)
    updated["Manual_Reviewed"] = manual_review

    part_a = sum(
        _integer_value(updated, f"Q{question}", errors, 0, 2, warnings=warnings)
        for question in range(1, 11)
    )
    q11_score = _integer_value(updated, "Q11", errors, 0, 8, warnings=warnings)

    for question in range(11, 15):
        choice_field = f"Q{question}_Choice"
        raw_choice = updated.get(choice_field, "-")
        choice = "-" if _is_missing_value(raw_choice) else str(raw_choice).strip().lower()
        if choice not in ("a", "b", "-"):
            errors.append(f"{choice_field} must be a, b, or -.")
            choice = "-"
        updated[choice_field] = choice
        if question == 11:
            if choice == "-" and q11_score:
                updated[choice_field] = "a"
                warnings.append("Q11_Choice auto-assigned 'a' for entered Part B marks.")
            continue

        score_i = _integer_value(updated, f"Q{question}_i", errors, 0, 8, warnings=warnings)
        score_ii = _integer_value(updated, f"Q{question}_ii", errors, 0, 8, warnings=warnings)
        if choice != "-" and score_i + score_ii > 16:
            errors.append(f"Q{question} exceeds the 16-mark Part C maximum.")

    # Part C Q12-Q14 a/b auto-assign when marks exist without a selected Either/Or choice
    selected_part_c = [
        question for question in (12, 13, 14)
        if updated.get(f"Q{question}_Choice") in ("a", "b")
    ]
    for question in (12, 13, 14):
        choice_field = f"Q{question}_Choice"
        has_marks = (updated.get(f"Q{question}_i", 0) or 0) > 0 or (updated.get(f"Q{question}_ii", 0) or 0) > 0
        if updated.get(choice_field) == "-" and has_marks:
            if len(selected_part_c) < 2:
                updated[choice_field] = "a"
                selected_part_c.append(question)
                warnings.append(f"{choice_field} auto-assigned 'a' for entered Part C marks.")
            else:
                errors.append(f"Q{question} has marks, but Part C already has two selected questions.")

    if len(selected_part_c) > 2:
        errors.append("Part C allows at most two answered questions among Q12-Q14.")

    part_b = q11_score if updated.get("Q11_Choice") in ("a", "b") else 0
    part_c = sum(
        int(updated.get(f"Q{question}_i", 0) or 0)
        + int(updated.get(f"Q{question}_ii", 0) or 0)
        for question in selected_part_c[:2]
    )
    updated["Part_A_Total (20)"] = part_a
    updated["Part_B_Total (8)"] = part_b
    updated["Part_C_Total (32)"] = part_c
    updated["Part_BC_Total (40)"] = part_b + part_c
    updated["Calculated_Total (60)"] = part_a + part_b + part_c

    written_total = updated.get("Written_Total")
    if not _is_missing_value(written_total):
        parsed = _integer_value(updated, "Written_Total", errors, 0, 60, warnings=warnings)
        updated["Written_Total"] = parsed
    else:
        updated["Written_Total"] = None

    needs_review = bool(warnings) or bool(updated.get("_Manual_Review", False))
    is_heuristic = bool(updated.get("_Heuristic_Estimated", False))
    if errors:
        status = "INVALID MARKS"
    elif not manual_review and is_heuristic:
        if updated["Written_Total"] is not None and updated["Calculated_Total (60)"] != updated["Written_Total"]:
            status = "AUTO-ESTIMATED (CHECK MISMATCH)"
        else:
            status = "AUTO-ESTIMATED (REVIEW)"
    elif not manual_review and bool(updated.get("_Low_Confidence", False)):
        status = "LOW CONFIDENCE"
    elif (not manual_review and needs_review) or updated["Written_Total"] is None:
        status = "MANUAL REVIEW REQUIRED"
    elif updated["Calculated_Total (60)"] != updated["Written_Total"]:
        status = "CHECK MISMATCH"
    else:
        status = "VERIFIED"
    updated["Verification_Status"] = status
    return updated, errors


def process_and_predict_sheet(
    img_bgr,
    layout,
    red_threshold,
    models_tuple,
    filename,
    auto_align=True,
    source_file=None,
    pdf_page=None,
):
    marks_model, marks_classes, choice_model, choice_classes = models_tuple
    cells = slice_cells_from_image(
        img_bgr, layout=layout, red_threshold=red_threshold, auto_align=auto_align
    )
    using_heuristic = marks_model is None or choice_model is None
    record = {
        "Roll_No": os.path.splitext(filename)[0],
        "Student_Name": "",
        "Course_Code": "26MCC11",
        "Source_File": source_file or filename,
        "PDF_Page": pdf_page if pdf_page is not None else "",
        "_Low_Confidence": False,
        "_Manual_Review": False,
        "_Heuristic_Estimated": using_heuristic,
        "Manual_Reviewed": False,
    }
    part_a_labels = tuple(str(v) for v in range(3))
    part_bc_labels = tuple(str(v) for v in range(9))

    for cell_name, data in cells.items():
        if cell_name == "Written_Total":
            written_total, confidence = recognize_written_total(
                data["raw"], marks_model, marks_classes, threshold=red_threshold
            )
            record[cell_name] = written_total
            if marks_model is None and written_total is not None:
                record["_Heuristic_Estimated"] = True
                record["_Manual_Review"] = True
            elif data["ink_ratio"] >= 0.003 and confidence < 0.70:
                record["_Manual_Review"] = True
                record["_Low_Confidence"] = confidence > 0.0
            continue
        if data["ink_ratio"] < 0.003:
            record[cell_name] = "-" if data["type"] == "choice" else 0
            continue
        if data["type"] == "choice":
            if choice_model is not None and choice_classes is not None:
                label, confidence = _predict_label_with_confidence(
                    data["mask"], choice_model, choice_classes
                )
                label = str(label).strip().lower() if label is not None else "-"
                if label in ("a", "b"):
                    record[cell_name] = label
                else:
                    _, v_center = _cell_ink_geometry(data["raw"], threshold=red_threshold)
                    record[cell_name] = estimate_choice_from_mask(data["mask"], v_center)
                    record["_Heuristic_Estimated"] = True
                if confidence < 0.70:
                    record["_Manual_Review"] = True
                    record["_Low_Confidence"] = record["_Low_Confidence"] or confidence > 0.0
            else:
                _, v_center = _cell_ink_geometry(data["raw"], threshold=red_threshold)
                record[cell_name] = estimate_choice_from_mask(data["mask"], v_center)
                record["_Heuristic_Estimated"] = True
                record["_Manual_Review"] = True
        else:
            allowed = part_a_labels if cell_name in {f"Q{q}" for q in range(1, 11)} else part_bc_labels
            if marks_model is not None and marks_classes is not None:
                label, confidence = _predict_label_with_confidence(
                    data["mask"], marks_model, marks_classes, allowed_labels=allowed
                )
                if str(label).lower() in ("empty", "blank", "none"):
                    record[cell_name] = 0
                else:
                    record[cell_name] = int(label) if label is not None and str(label).isdigit() else 0
                if confidence < 0.70:
                    record["_Manual_Review"] = True
                    record["_Low_Confidence"] = record["_Low_Confidence"] or confidence > 0.0
            else:
                aspect, _ = _cell_ink_geometry(data["raw"], threshold=red_threshold)
                record[cell_name] = estimate_digit_from_mask(
                    data["mask"], allowed, aspect=aspect, ink_ratio=data["ink_ratio"]
                )
                record["_Heuristic_Estimated"] = True
                record["_Manual_Review"] = True

    # Auto-resolve >2 Part C selections on scanned sheets by keeping top 2 ink/score questions
    active_part_c = []
    for q in (12, 13, 14):
        q_score = (record.get(f"Q{q}_i", 0) or 0) + (record.get(f"Q{q}_ii", 0) or 0)
        q_choice = record.get(f"Q{q}_Choice", "-")
        if q_choice in ("a", "b") or q_score > 0:
            ink = (
                cells[f"Q{q}_i"]["ink_ratio"]
                + cells[f"Q{q}_ii"]["ink_ratio"]
                + cells[f"Q{q}_Choice"]["ink_ratio"]
            )
            active_part_c.append((q_score, ink, q))
    if len(active_part_c) > 2:
        active_part_c.sort(reverse=True)
        for _, _, drop_q in active_part_c[2:]:
            record[f"Q{drop_q}_Choice"] = "-"
            record[f"Q{drop_q}_i"] = 0
            record[f"Q{drop_q}_ii"] = 0
            record["_Manual_Review"] = True

    record, _ = recalculate_record(record)
    return record


def slice_and_save_dataset_boxes(img_bgr, filename, layout=None, red_threshold=18, auto_align=True):
    """Save unique raw crops, red masks, overlays and a per-sheet manifest."""
    root = os.path.join("data", "cropped_boxes")
    directories = {
        "raw": os.path.join(root, "raw"),
        "masks": os.path.join(root, "masks"),
        "previews": os.path.join(root, "previews"),
        "written_total": os.path.join(root, "written_total"),
    }
    for path in directories.values():
        os.makedirs(path, exist_ok=True)
    base = os.path.splitext(os.path.basename(filename))[0]
    digest = hashlib.sha256(img_bgr.tobytes()).hexdigest()[:12]
    unique_base = f"{base}_{digest}"
    cells = slice_cells_from_image(
        img_bgr, layout=layout, red_threshold=red_threshold, auto_align=auto_align
    )
    manifest = {
        "original_filename": filename,
        "image_sha256_prefix": digest,
        "cells": [],
    }
    for cell_name, cell_data in cells.items():
        is_total = cell_name == "Written_Total"
        raw_dir = directories["written_total"] if is_total else directories["raw"]
        mask_dir = directories["written_total"] if is_total else directories["masks"]
        raw_path = os.path.join(raw_dir, f"{unique_base}_{cell_name}_raw.png")
        mask_path = os.path.join(mask_dir, f"{unique_base}_{cell_name}_mask.png")
        if not cv2.imwrite(raw_path, cell_data["raw"]):
            raise OSError(f"Could not save raw crop '{raw_path}'.")
        if not cv2.imwrite(mask_path, cell_data["mask"]):
            raise OSError(f"Could not save red-ink mask '{mask_path}'.")
        manifest["cells"].append({
            "cell_name": cell_name,
            "ink_ratio": cell_data["ink_ratio"],
            "status": "ink_detected" if cell_data["ink_ratio"] >= 0.003 else "empty_or_low_ink",
            "raw_path": raw_path,
            "mask_path": mask_path,
        })

    preview_path = os.path.join(directories["previews"], f"{unique_base}_roi.png")
    if not cv2.imwrite(
        preview_path, draw_roi_overlay(img_bgr, layout=layout, auto_align=auto_align)
    ):
        raise OSError(f"Could not save ROI preview '{preview_path}'.")
    manifest["preview_path"] = preview_path
    manifest_path = os.path.join(directories["previews"], f"{unique_base}_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
    return len(cells)


def batch_slice_folder(input_dir=os.path.join("data", "raw_sheets")):
    """Slice all exam front-page images from the local raw-sheets folder."""
    ensure_project_directories()
    if not os.path.exists(input_dir):
        print(f"Directory '{input_dir}' not found.")
        return
    files = sorted(
        filename for filename in os.listdir(input_dir)
        if filename.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if not files:
        print(f"No images found in '{input_dir}/'.")
        return
    total = 0
    for filename in files:
        image = cv2.imread(os.path.join(input_dir, filename))
        if image is not None:
            total += slice_and_save_dataset_boxes(image, filename)
        else:
            print(f"[WARN] Could not decode image: {filename}")
    print(f"[OK] Sliced {len(files)} sheets -> {total} masks saved in data/cropped_boxes/masks/.")


def export_records_to_excel(records):
    return build_excel_workbook(records, output_path=None)


def trigger_model_training():
    return run_training_pipeline()


def get_models():
    return load_trained_models()


def get_local_dataset_summary():
    return get_dataset_summary()


def get_ml_backend_status():
    return ml_backend_status()
