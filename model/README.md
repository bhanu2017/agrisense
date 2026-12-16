# Trained model

This folder **does not include the model file** in the repository because it exceeds GitHub's
100 MB file size limit. You need to add it yourself:

1. Place `plant_disease_recog_model_pwp.keras` (EfficientNetB4, 160x160 input, 39 classes)
   and `labels.json` inside this `model/` folder.
2. It has `Rescaling(1/255)` + `Normalization` built in, so `MODEL_INPUT_SCALE = 1.0`
   is correct (raw 0-255 pixels are fed to the model).
- `labels.json` — the 39 class names in the exact output order of your model.
3. The `.gitignore` excludes `*.keras`, `*.h5`, `*.pb`, and the entire `model/` folder,
   so your local model file will not be committed.

## Why the order matters

The model outputs 39 numbers; position 0 is the first label in `labels.json`,
position 1 the second, and so on. If the order is wrong, every prediction is wrong.
The order below matches your `train_dataset.class_names` list:

```
0  Apple_scab
1  Apple_black_rot
2  Apple_cedar_apple_rust
3  Apple_healthy
4  Background_without_leaves      <- used to reject non-leaf photos
5  Blueberry_healthy
6  Cherry_powdery_mildew
7  Cherry_healthy
8  Corn_gray_leaf_spot
9  Corn_common_rust
10 Corn_northern_leaf_blight
11 Corn_healthy
12 Grape_black_rot
13 Grape_black_measles
14 Grape_leaf_blight
15 Grape_healthy
16 Orange_haunglongbing
17 Peach_bacterial_spot
18 Peach_healthy
19 Pepper_bacterial_spot
20 Pepper_healthy
21 Potato_early_blight
22 Potato_healthy
23 Potato_late_blight
24 Raspberry_healthy
25 Soybean_healthy
26 Squash_powdery_mildew
27 Strawberry_healthy
28 Strawberry_leaf_scorch
29 Tomato_bacterial_spot
30 Tomato_early_blight
31 Tomato_healthy
32 Tomato_late_blight
33 Tomato_leaf_mold
34 Tomato_septoria_leaf_spot
35 Tomato_spider_mites_two-spotted_spider_mite
36 Tomato_target_spot
37 Tomato_mosaic_virus
38 Tomato_yellow_leaf_curl_virus
```

## Check the model on your own machine

TensorFlow is required for real predictions (it is not installed in the build
environment). After `pip install -r requirements-model.txt`, you can confirm the
model and labels line up with:

```bash
python manage.py check_model
```

This loads the model, prints the class count and input shape, and warns if the
number of labels does not match the model's output.
