from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SECRET_KEY = 'django-insecure-agrisense-dev-key-change-before-deploy'
DEBUG = True
ALLOWED_HOSTS = ['*']
INSTALLED_APPS = ['django.contrib.staticfiles', 'detector']
MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
]
ROOT_URLCONF = 'agrisense.urls'
WSGI_APPLICATION = 'agrisense.wsgi.application'
ASGI_APPLICATION = 'agrisense.asgi.application'
TEMPLATES = [{'BACKEND': 'django.template.backends.django.DjangoTemplates', 'DIRS': [], 'APP_DIRS': True, 'OPTIONS': {'context_processors': ['django.template.context_processors.csrf']}}]
DATABASES = {'default': {'ENGINE': 'django.db.backends.sqlite3', 'NAME': BASE_DIR / 'db.sqlite3'}}
LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'Asia/Kolkata'
USE_I18N = True
USE_TZ = True
STATIC_URL = 'static/'
STATIC_ROOT = BASE_DIR / 'staticfiles'
MEDIA_URL = 'media/'
MEDIA_ROOT = BASE_DIR / 'media'
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'
# Put your Keras model in model/ (e.g. agrisense_model.keras or .h5) and
# list its class labels in exact output order in model/labels.json.
# With no model file present, the site runs in clearly-labelled demo mode.
MODEL_DIR = BASE_DIR / 'model'
MODEL_LABELS_FILE = MODEL_DIR / 'labels.json'
# Use 255.0 if training used rescale=1./255; use 1.0 if the model already
# contains a Rescaling layer.
MODEL_INPUT_SCALE = 1.0
LEAF_MIN_GREEN_RATIO = 0.08
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
