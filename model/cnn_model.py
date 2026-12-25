import json
import os

import cv2
import joblib
import numpy as np

SAVED_MODELS_DIR = "saved_models"
MARKS_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "marks_model.joblib")
MARKS_CLASSES_PATH = os.path.join(SAVED_MODELS_DIR, "marks_hog_classes.json")
CHOICE_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "choice_model.joblib")
CHOICE_CLASSES_PATH = os.path.join(SAVED_MODELS_DIR, "choice_hog_classes.json")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def ensure_project_directories():
    for path in (
        os.path.join("data", "raw_sheets"),
        os.path.join("data", "cropped_boxes", "raw"),
        os.path.join("data", "cropped_boxes", "masks"),
        os.path.join("data", "cropped_boxes", "previews"),
        os.path.join("data", "cropped_boxes", "written_total"),
        os.path.join("data", "dataset", "digits"),
        os.path.join("data", "dataset", "choices"),
        SAVED_MODELS_DIR,
    ):
        os.makedirs(path, exist_ok=True)


def count_images_in_folder(folder_path):
    if not os.path.isdir(folder_path):
        return 0
    return sum(
        1
        for root, _, files in os.walk(folder_path)
        for filename in files
        if filename.lower().endswith(IMAGE_EXTENSIONS)
    )


def get_dataset_summary():
    summary = {"digits": {}, "choices": {}}
    for key, path in (
        ("digits", os.path.join("data", "dataset", "digits")),
        ("choices", os.path.join("data", "dataset", "choices")),
    ):
        if not os.path.isdir(path):
            continue
        for name in sorted(os.listdir(path)):
            class_path = os.path.join(path, name)
            if os.path.isdir(class_path):
                count = count_images_in_folder(class_path)
                if count:
                    summary[key][name] = count
    return summary


def _normalize_training_image(image):
    if image is None:
        raise ValueError("Training image could not be decoded.")
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(binary)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    if coords is None:
        return canvas
    x, y, width, height = cv2.boundingRect(coords)
    crop = binary[y:y + height, x:x + width]
    scale = 20.0 / max(width, height)
    out_width = max(1, int(round(width * scale)))
    out_height = max(1, int(round(height * scale)))
    resized = cv2.resize(crop, (out_width, out_height), interpolation=cv2.INTER_AREA)
    x_offset, y_offset = (28 - out_width) // 2, (28 - out_height) // 2
    canvas[y_offset:y_offset + out_height, x_offset:x_offset + out_width] = resized
    return canvas


def extract_hog_features(image):
    """Normalize once and return the shared 441-value unsigned HOG vector."""
    if isinstance(image, (str, os.PathLike)):
        image = cv2.imread(os.fspath(image), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Image could not be read.")
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = _normalize_training_image(image).astype(np.float32)
    grad_x = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(grad_x, grad_y, angleInDegrees=True)
    angle_bins = np.floor((angle % 180.0) / 20.0).astype(np.int32)
    angle_bins = np.minimum(angle_bins, 8)
    features = np.zeros((7, 7, 9), dtype=np.float32)
    for row in range(7):
        for column in range(7):
            y0, x0 = row * 4, column * 4
            features[row, column] = np.bincount(
                angle_bins[y0:y0 + 4, x0:x0 + 4].ravel(),
                weights=magnitude[y0:y0 + 4, x0:x0 + 4].ravel(),
                minlength=9,
            )[:9]
    vector = features.ravel()
    return vector / (np.linalg.norm(vector) + 1e-6)


def _load_custom_images(dataset_dir):
    images, labels, class_names = [], [], []
    if not os.path.isdir(dataset_dir):
        return np.empty((0, 441), dtype=np.float32), np.array([], dtype=np.int64), []
    for class_name in sorted(os.listdir(dataset_dir)):
        class_dir = os.path.join(dataset_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        class_features = []
        for root, _, filenames in os.walk(class_dir):
            for filename in sorted(filenames):
                if not filename.lower().endswith(IMAGE_EXTENSIONS):
                    continue
                image = cv2.imread(os.path.join(root, filename), cv2.IMREAD_GRAYSCALE)
                if image is not None:
                    class_features.append(extract_hog_features(image))
        if class_features:
            class_index = len(class_names)
            class_names.append(class_name)
            images.extend(class_features)
            labels.extend([class_index] * len(class_features))
    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.int64), class_names


def train_from_custom_dataset(dataset_dir, model_path, classes_path):
    features, labels, class_names = _load_custom_images(dataset_dir)
    counts = np.bincount(labels, minlength=len(class_names)) if class_names else np.array([])
    if len(class_names) < 2 or len(features) < 4 or (counts.size and counts.min() < 2):
        return {
            "trained": False,
            "accuracy": None,
            "samples": int(len(features)),
            "classes": int(len(class_names)),
            "reason": "Need at least two labeled classes with at least two real samples per class.",
        }

    try:
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
    except (ImportError, OSError) as exc:
        return {
            "trained": False,
            "accuracy": None,
            "samples": int(len(features)),
            "classes": int(len(class_names)),
            "reason": f"scikit-learn/SVC unavailable: {exc}",
        }

    evaluation_accuracy = None
    try:
        if counts.min() >= 4:
            train_x, test_x, train_y, test_y = train_test_split(
                features, labels, test_size=0.25, random_state=42, stratify=labels
            )
            evaluation_model = make_pipeline(
                StandardScaler(),
                SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42),
            )
            evaluation_model.fit(train_x, train_y)
            evaluation_accuracy = float(accuracy_score(test_y, evaluation_model.predict(test_x)))

        model = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42),
        )
        model.fit(features, labels)
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model, model_path)
        with open(classes_path, "w", encoding="utf-8") as file:
            json.dump({str(index): name for index, name in enumerate(class_names)}, file, indent=2)
    except (ImportError, OSError, ValueError) as exc:
        return {
            "trained": False,
            "accuracy": None,
            "samples": int(len(features)),
            "classes": int(len(class_names)),
            "reason": f"Training or model save failed: {exc}",
        }
    return {
        "trained": True,
        "accuracy": evaluation_accuracy,
        "samples": int(len(features)),
        "classes": int(len(class_names)),
        "reason": "",
    }


def run_training_pipeline():
    ensure_project_directories()
    marks_result = train_from_custom_dataset(
        os.path.join("data", "dataset", "digits"),
        MARKS_MODEL_PATH,
        MARKS_CLASSES_PATH,
    )
    choice_result = train_from_custom_dataset(
        os.path.join("data", "dataset", "choices"),
        CHOICE_MODEL_PATH,
        CHOICE_CLASSES_PATH,
    )
    return {"marks": marks_result, "choices": choice_result}


def ml_backend_status():
    """Check whether scikit-learn SVM binaries load cleanly in this environment."""
    try:
        from sklearn.svm import SVC  # noqa: F401
    except (ImportError, OSError) as exc:
        return {
            "available": False,
            "reason": (
                f"scikit-learn is blocked or unavailable in this environment ({exc}). "
                "An authorized administrator must review blocked native binaries such as "
                "_isfinite.cp312-win_amd64.pyd."
            ),
        }
    return {"available": True, "reason": ""}


_PROTOTYPE_CACHE = {}


def _build_prototype_bank(labels):
    key = tuple(labels)
    if key in _PROTOTYPE_CACHE:
        return _PROTOTYPE_CACHE[key]
    fonts = (
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
    )
    bank = {}
    for label in labels:
        vecs, masks = [], []
        for font in fonts:
            for angle in (-10, 0, 10):
                canvas = np.zeros((48, 48), dtype=np.uint8)
                (tw, th), _ = cv2.getTextSize(label, font, 0.95, 2)
                x = max(2, (48 - tw) // 2)
                y = max(th + 2, (48 + th) // 2)
                cv2.putText(canvas, label, (x, y), font, 0.95, 255, 2, cv2.LINE_AA)
                if angle != 0:
                    rot = cv2.getRotationMatrix2D((24, 24), angle, 1.0)
                    canvas = cv2.warpAffine(canvas, rot, (48, 48), borderValue=0)
                _, bw = cv2.threshold(canvas, 64, 255, cv2.THRESH_BINARY)
                norm = _normalize_training_image(bw)
                vecs.append(extract_hog_features(norm))
                masks.append(norm.astype(np.float32) / 255.0)
        bank[label] = (np.stack(vecs), np.stack(masks))
    _PROTOTYPE_CACHE[key] = bank
    return bank


def _count_mask_holes(mask):
    _, bw = cv2.threshold(mask, 64, 255, cv2.THRESH_BINARY)
    padded = cv2.copyMakeBorder(bw, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    holes = 0
    for idx, hier in enumerate(hierarchy[0]):
        if hier[3] != -1 and cv2.contourArea(contours[idx]) >= 4:
            holes += 1
    return holes


def _score_mask_against_labels(mask, labels, aspect=1.0, holes=0, ink_ratio=0.0):
    vec = extract_hog_features(mask)
    m_norm = mask.astype(np.float32) / 255.0
    m_l2 = float(np.linalg.norm(m_norm)) + 1e-6
    bank = _build_prototype_bank(labels)
    scores = {}
    for lbl in labels:
        hog_bank, px_bank = bank[lbl]
        hog_sim = float(np.max(hog_bank @ vec))
        px_flat = px_bank.reshape(len(px_bank), -1)
        denom = np.linalg.norm(px_flat, axis=1) * m_l2
        px_sim = float(np.max((px_flat @ m_norm.ravel()) / np.maximum(denom, 1e-6)))
        score = 0.65 * hog_sim + 0.35 * px_sim
        if lbl == "1" and aspect < 0.55 and holes == 0:
            score += 0.14
        elif lbl in ("0", "6", "8", "9") and holes >= 1:
            score += 0.08
        if lbl == "8" and holes >= 2:
            score += 0.12
        if lbl == "2" and aspect >= 0.55 and holes == 0:
            score += 0.06
        if lbl == "0" and ink_ratio < 0.005 and holes == 0:
            score -= 0.05
        scores[lbl] = score
    return scores


def estimate_digit_from_mask(mask, allowed_labels, aspect=1.0, ink_ratio=0.0):
    """Offline heuristic digit estimator using HOG + pixel template correlation & ink geometry."""
    if mask is None or np.count_nonzero(mask) == 0:
        return 0
    labels = tuple(str(lbl) for lbl in allowed_labels)
    holes = _count_mask_holes(mask)
    scores = _score_mask_against_labels(mask, labels, aspect=aspect, holes=holes, ink_ratio=ink_ratio)
    best_lbl = max(labels, key=lambda lbl: scores[lbl])
    return int(best_lbl)


def estimate_written_total_from_masks(digit_items):
    """Estimate a 0-60 Written_Total from 1 or 2 normalized digit (mask, aspect) tuples."""
    if not digit_items:
        return None
    digit_labels = tuple(str(d) for d in range(10))
    per_digit_scores = []
    for mask, aspect in digit_items[:2]:
        if mask is None or np.count_nonzero(mask) == 0:
            return None
        holes = _count_mask_holes(mask)
        per_digit_scores.append(
            _score_mask_against_labels(mask, digit_labels, aspect=aspect, holes=holes)
        )
    if len(per_digit_scores) == 1:
        best = max(digit_labels, key=lambda d: per_digit_scores[0][d])
        return int(best)
    # Choose best 2-digit combination strictly in 0..60
    best_val, best_score = None, -1e9
    s0, s1 = per_digit_scores[0], per_digit_scores[1]
    for d0 in ("0", "1", "2", "3", "4", "5", "6"):
        max_d1 = ("0",) if d0 == "6" else digit_labels
        for d1 in max_d1:
            combined = s0[d0] + s1[d1]
            if combined > best_score:
                best_score = combined
                best_val = int(d0 + d1)
    return best_val


def estimate_choice_from_mask(mask, vertical_center=0.5):
    """Offline heuristic Either/Or estimator ('a' vs 'b') using HOG similarity & row position."""
    if mask is None or np.count_nonzero(mask) == 0:
        return "-"
    labels = ("a", "b")
    vec = extract_hog_features(mask)
    m_norm = mask.astype(np.float32) / 255.0
    m_l2 = float(np.linalg.norm(m_norm)) + 1e-6
    bank = _build_prototype_bank(labels)
    scores = {}
    for lbl in labels:
        hog_bank, px_bank = bank[lbl]
        hog_sim = float(np.max(hog_bank @ vec))
        px_flat = px_bank.reshape(len(px_bank), -1)
        denom = np.linalg.norm(px_flat, axis=1) * m_l2
        px_sim = float(np.max((px_flat @ m_norm.ravel()) / np.maximum(denom, 1e-6)))
        scores[lbl] = 0.65 * hog_sim + 0.35 * px_sim
    # In KEC choice boxes, 'a' sits in upper half (i) and 'b' in lower half (ii)
    if vertical_center < 0.48:
        scores["a"] += 0.12
    elif vertical_center > 0.55:
        scores["b"] += 0.12
    return "a" if scores["a"] >= scores["b"] else "b"


def load_trained_models():
    models = []
    for model_path, classes_path in (
        (MARKS_MODEL_PATH, MARKS_CLASSES_PATH),
        (CHOICE_MODEL_PATH, CHOICE_CLASSES_PATH),
    ):
        if not (os.path.isfile(model_path) and os.path.isfile(classes_path)):
            models.extend((None, None))
            continue
        try:
            model = joblib.load(model_path)
            with open(classes_path, "r", encoding="utf-8") as file:
                class_map = json.load(file)
            models.extend((model, class_map))
        except (ImportError, OSError, EOFError, ValueError):
            models.extend((None, None))
    return tuple(models)
