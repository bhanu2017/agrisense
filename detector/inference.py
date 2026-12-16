import json
from functools import lru_cache
from pathlib import Path

from django.conf import settings
from PIL import Image

from .pesticide_data import pesticide_for

# Class index 4 in the trained model means "no leaf in the photo".
BACKGROUND_MARKERS = ('background', 'without_leaves', 'without leaves')


def pretty_label(label):
    text = str(label).replace('___', ' ').replace('_', ' ').strip()
    return text[:1].upper() + text[1:] if text else 'Unknown'


def split_label(label):
    """Return (crop, disease) from labels like 'Tomato_early_blight' or
    'Tomato___Early_blight'. The first token is always the crop name."""
    raw = str(label)
    if '___' in raw:
        crop, disease = raw.split('___', 1)
    elif '_' in raw:
        crop, disease = raw.split('_', 1)
    else:
        crop, disease = '', raw
    return pretty_label(crop), pretty_label(disease)


def is_background(label):
    text = str(label).lower()
    return any(marker in text for marker in BACKGROUND_MARKERS)


def image_stats(image):
    small = image.convert('RGB').resize((128, 128))
    pixels = list(small.getdata())
    total = max(len(pixels), 1)
    green = sum(1 for r, g, b in pixels if g > 55 and g > r + 12 and g > b + 8)
    yellow_green = sum(1 for r, g, b in pixels if g > 70 and r > 70 and b < g - 25)
    spots = sum(1 for r, g, b in pixels if r > g + 18 and g > b and 35 < r < 190)
    dark = sum(1 for r, g, b in pixels if r < 65 and g < 80 and b < 65)
    return {
        'green_ratio': green / total,
        'vegetation_ratio': (green + yellow_green) / total,
        'spot_ratio': spots / total,
        'dark_ratio': dark / total,
    }


def is_leaf(stats):
    return stats['vegetation_ratio'] >= settings.LEAF_MIN_GREEN_RATIO


def severity_from_confidence(confidence):
    # Version 1 decision: confidence is used as the severity proxy.
    if confidence >= 0.85:
        return 'High'
    if confidence >= 0.65:
        return 'Medium'
    return 'Low'


def find_model_file():
    model_dir = Path(settings.MODEL_DIR)
    if not model_dir.exists():
        return None
    for pattern in ('*.keras', '*.h5'):
        files = sorted(model_dir.glob(pattern))
        if files:
            return files[0]
    return None


@lru_cache(maxsize=1)
def load_labels():
    try:
        labels = json.loads(Path(settings.MODEL_LABELS_FILE).read_text(encoding='utf-8'))
        return [str(x) for x in labels]
    except Exception:
        return []


@lru_cache(maxsize=1)
def load_model():
    path = find_model_file()
    if path is None:
        return None
    try:
        import tensorflow as tf  # imported lazily so the site runs without TF
        return tf.keras.models.load_model(str(path), compile=False)
    except Exception:
        return None


def model_status():
    path = find_model_file()
    if path is None:
        return {'mode': 'demo', 'detail': 'No model file in model/ - demo predictions'}
    if load_model() is None:
        return {'mode': 'demo', 'detail': f'Found {path.name} but could not load it (is TensorFlow installed?)'}
    return {'mode': 'model', 'detail': f'Model loaded: {path.name}'}


def _preprocess(image, size):
    import numpy as np
    img = image.convert('RGB').resize(size)
    # The trained model already contains Rescaling(1/255) + Normalization,
    # so MODEL_INPUT_SCALE is 1.0 and raw 0-255 pixels are fed in.
    arr = np.asarray(img, dtype='float32') / float(settings.MODEL_INPUT_SCALE)
    return arr[None, ...]


def _model_predict(image, labels):
    model = load_model()
    if model is None or not labels:
        return None
    try:
        height = model.input_shape[1] or 160
        width = model.input_shape[2] or 160
        batch = _preprocess(image, (width, height))
        output = model.predict(batch, verbose=0)[0]
        probs = [float(v) for v in output]
        if len(probs) != len(labels):
            return None
        # The model uses a sigmoid output layer (one independent probability per
        # class), but the 39 classes are mutually exclusive. Convert sigmoid
        # scores back to logits, apply softmax across all classes, and take the
        # top softmax probability as the confidence. This gives a real
        # probability distribution that sums to 100% instead of independent
        # sigmoid values that can all saturate near 1.0.
        import math
        eps = 1e-7
        logits = [math.log(max(p, eps) / max(1.0 - p, eps)) for p in probs]
        m = max(logits)
        exps = [math.exp(l - m) for l in logits]
        total = sum(exps)
        softmax = [e / total for e in exps] if total > 0 else [1.0 / len(probs)] * len(probs)
        best = max(range(len(softmax)), key=lambda i: softmax[i])
        confidence = min(softmax[best], 0.999)
        return {'label': labels[best], 'confidence': round(confidence, 4)}
    except Exception:
        return None


def _demo_predict(image, stats):
    # Clearly-labelled heuristic used only until TensorFlow/model is available.
    if stats['spot_ratio'] > 0.16:
        label, conf = 'Tomato_early_blight', 0.72
    elif stats['spot_ratio'] > 0.07:
        label, conf = 'Tomato_late_blight', 0.58
    else:
        label, conf = 'Tomato_healthy', 0.93
    return {'label': label, 'confidence': conf}


def _not_leaf_response():
    return {
        'ok': False,
        'reason': 'not_leaf',
        'message': 'This does not look like a leaf. Please upload a clear photo of a single leaf.',
    }


def analyze(image):
    stats = image_stats(image)
    labels = load_labels()
    prediction = _model_predict(image, labels)

    if prediction is not None:
        mode = 'model'
        # The trained model has its own "Background_without_leaves" class,
        # which is far more reliable than the colour heuristic.
        if is_background(prediction['label']):
            return _not_leaf_response()
    else:
        mode = 'demo'
        if not is_leaf(stats):
            return _not_leaf_response()
        prediction = _demo_predict(image, stats)

    crop, disease = split_label(prediction['label'])
    healthy = 'healthy' in str(prediction['label']).lower()
    confidence = prediction['confidence']

    result = {
        'ok': True,
        'mode': mode,
        'crop': crop,
        'disease': disease,
        'healthy': healthy,
        'confidence': round(confidence * 100, 1),
        'severity': None,
        'pesticide': None,
        'stats': {k: round(v * 100, 1) for k, v in stats.items()},
    }
    if not healthy:
        result['severity'] = severity_from_confidence(confidence)
        result['pesticide'] = pesticide_for(f'{crop} {disease}')
    return result
