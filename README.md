# AgriSense

A multilingual voice-response website for plant leaf disease identification, severity assessment, and pesticide recommendation. Backend: Django. Frontend: HTML, CSS, and JavaScript with browser text-to-speech, so no extra frontend framework is needed.

## What it does

- Farmer first selects English, Telugu, or Hindi.
- A voice guide highlights one part of the page at a time while blurring the rest, with an arrow and Next/Skip controls.
- Farmer uploads or photographs one leaf.
- If the image does not look like a leaf, the site shows and speaks an alert asking for only a clear leaf image.
- Healthy result is shown in green.
- Diseased result is shown in red with crop, disease name, confidence score, severity (Low/Medium/High, currently derived from confidence), and pesticide name, dosage, precautions, price, ingredients, and how to use it.
- The result is spoken in the selected language, with a Listen again button.

## Run it

```bash
cd agrisense
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-model.txt   # TensorFlow, for real predictions
python manage.py runserver
```

Open http://127.0.0.1:8000/

## The trained model

The trained model file is **not included in this repository** because it exceeds GitHub's
100 MB file size limit. You need to add it yourself:

1. Place `plant_disease_recog_model_pwp.keras` (EfficientNetB4, 160x160 input, 39 classes)
   and `labels.json` inside the `model/` folder.
2. The model has `Rescaling(1/255)` + `Normalization` built in, so `MODEL_INPUT_SCALE = 1.0`
   is correct in `agrisense/settings.py` (raw 0-255 pixels are fed to it).
3. The `.gitignore` excludes `*.keras`, `*.h5`, `*.pb`, and the entire `model/` folder,
   so your local model file will not be committed.

To run real predictions, install the model runtime:

```bash
pip install -r requirements-model.txt
```

Then confirm everything lines up (prints the class count and input shape, and warns
if `labels.json` does not match the model's outputs):

```bash
python manage.py check_model
```

Restart Django. The footer badge changes from demo mode to the loaded model name.

Until TensorFlow is installed, the site runs in a clearly labelled demo mode using a
simple colour heuristic, only so the full flow can be tested. Demo predictions are not
real disease detection.

### Non-leaf photos

Your model has a dedicated `Background_without_leaves` class (index 4). When the model
is loaded, that class is what triggers the "please upload only leaf images" alert — it is
far more reliable than a colour check. The colour heuristic is only used in demo mode.

## Important notes

- Pesticide entries in `detector/pesticide_data.py` are editable sample data. Verify pesticide name, dosage, price, ingredients, precautions, and waiting period against the product label and local agricultural guidance before showing them to farmers.
- Severity is currently based on prediction confidence, as selected for version 1. This is a placeholder proxy, not a true measure of infected leaf area.
- Leaf validation uses the model's own `Background_without_leaves` class when the model is loaded; a vegetation-colour check is used only in demo mode.
- Voice uses the browser's built-in text-to-speech. Telugu and Hindi voices depend on the farmer's phone/browser; Chrome on Android usually works best.

## Project structure

```text
agrisense/
  manage.py
  requirements.txt
  requirements-model.txt
  model/                 <- add trained .keras model + labels.json here (not in repo, see below)
  agrisense/             <- Django settings and root URLs
  detector/
    views.py             <- page + /api/predict/ endpoint
    inference.py         <- leaf check, Keras inference, severity
    pesticide_data.py    <- editable sample pesticide recommendations
    templates/detector/index.html
    static/detector/styles.css
    static/detector/app.js   <- languages, voice guide, upload, spoken result
```
