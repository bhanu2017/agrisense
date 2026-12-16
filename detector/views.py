import io

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST
from PIL import Image, UnidentifiedImageError

from .inference import analyze, model_status


@require_GET
def index(request):
    return render(request, 'detector/index.html', {'status': model_status()})


@require_GET
def health(request):
    return JsonResponse({'ok': True, **model_status()})


@require_POST
def predict(request):
    upload = request.FILES.get('image')
    if upload is None:
        return JsonResponse({'ok': False, 'reason': 'no_image', 'message': 'Please choose a leaf image first.'}, status=400)
    if upload.size > settings.MAX_UPLOAD_BYTES:
        return JsonResponse({'ok': False, 'reason': 'too_large', 'message': 'Image is too large. Please upload an image under 10 MB.'}, status=400)
    try:
        image = Image.open(io.BytesIO(upload.read()))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError):
        return JsonResponse({'ok': False, 'reason': 'invalid_image', 'message': 'That file could not be read as an image. Please upload a JPG or PNG leaf photo.'}, status=400)
    return JsonResponse(analyze(image))
