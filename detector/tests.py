import io
import json

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase
from PIL import Image, ImageDraw

from .inference import is_background, split_label


def make_upload(name, draw_fn):
    image = Image.new('RGB', (256, 256), (35, 150, 60))
    draw_fn(ImageDraw.Draw(image))
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return SimpleUploadedFile(name, buffer.getvalue(), content_type='image/png')


class LabelTests(SimpleTestCase):
    def test_split_label_single_underscore(self):
        crop, disease = split_label('Tomato_early_blight')
        self.assertEqual(crop, 'Tomato')
        self.assertEqual(disease, 'Early blight')

    def test_split_label_triple_underscore(self):
        crop, disease = split_label('Tomato___Early_blight')
        self.assertEqual(crop, 'Tomato')
        self.assertEqual(disease, 'Early blight')

    def test_background_class_is_detected(self):
        self.assertTrue(is_background('Background_without_leaves'))
        self.assertFalse(is_background('Tomato_healthy'))


class AgriSenseFlowTests(SimpleTestCase):
    def predict(self, upload):
        response = self.client.post('/api/predict/', {'image': upload})
        self.assertEqual(response.status_code, 200)
        return json.loads(response.content)

    def test_index_loads(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'AgriSense')

    def test_healthy_leaf(self):
        data = self.predict(make_upload('healthy.png', lambda d: None))
        self.assertTrue(data['ok'])
        self.assertTrue(data['healthy'])
        self.assertIsNone(data['pesticide'])

    def test_diseased_leaf_has_severity_and_pesticide(self):
        def spots(draw):
            for x in range(0, 256, 32):
                for y in range(0, 256, 32):
                    draw.rectangle([x, y, x + 24, y + 24], fill=(150, 80, 30))
        data = self.predict(make_upload('diseased.png', spots))
        self.assertTrue(data['ok'])
        self.assertFalse(data['healthy'])
        self.assertIn(data['severity'], ['Low', 'Medium', 'High'])
        for field in ['pesticide_name', 'dosage', 'precautions', 'price', 'ingredients', 'how_to_use']:
            self.assertTrue(data['pesticide'][field])

    def test_non_leaf_is_rejected(self):
        def blue(draw):
            draw.rectangle([0, 0, 256, 256], fill=(40, 80, 180))
        data = self.predict(make_upload('not-leaf.png', blue))
        self.assertFalse(data['ok'])
        self.assertEqual(data['reason'], 'not_leaf')

    def test_labels_file_has_39_classes(self):
        from .inference import load_labels
        self.assertEqual(len(load_labels()), 39)
