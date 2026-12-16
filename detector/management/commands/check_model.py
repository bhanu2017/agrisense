from django.core.management.base import BaseCommand

from detector.inference import find_model_file, load_labels, load_model


class Command(BaseCommand):
    help = 'Load the trained model and check that labels match its outputs.'

    def handle(self, *args, **options):
        path = find_model_file()
        if path is None:
            self.stderr.write('No .keras/.h5 model found in model/.')
            return
        self.stdout.write(f'Model file: {path.name}')

        labels = load_labels()
        self.stdout.write(f'Labels in labels.json: {len(labels)}')

        model = load_model()
        if model is None:
            self.stderr.write('Could not load the model. Is TensorFlow installed?')
            self.stderr.write('Run: pip install -r requirements-model.txt')
            return

        self.stdout.write(f'Model input shape: {model.input_shape}')
        outputs = int(model.output_shape[-1])
        self.stdout.write(f'Model output classes: {outputs}')

        if outputs != len(labels):
            self.stderr.write(
                f'MISMATCH: model outputs {outputs} classes but labels.json has '
                f'{len(labels)}. Predictions will be wrong until these match.'
            )
            return
        self.stdout.write(self.style.SUCCESS('OK: labels match model outputs.'))
