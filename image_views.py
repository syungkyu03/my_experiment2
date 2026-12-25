"""Pixel preprocessing shared by Phase 2B, Phase 3 and Phase 5A."""

import io

from PIL import Image, ImageFilter, ImageOps


BILINEAR = Image.Resampling.BILINEAR
SIZE = (512, 512)


def base_view(image, condition='original'):
    image = ImageOps.exif_transpose(image).convert('RGB')
    if 'crop' in condition.split('_'):
        return ImageOps.fit(image, SIZE, method=BILINEAR)
    if 'padding' in condition.split('_'):
        return ImageOps.pad(image, SIZE, method=BILINEAR, color=(128, 128, 128))
    return image.resize(SIZE, BILINEAR)


def perturb_view(image, condition):
    for operation in condition.split('_'):
        if operation.startswith('resize'):
            size = int(operation[6:])
            image = image.resize((size, size), BILINEAR).resize(SIZE, BILINEAR)
        elif operation.startswith('blur'):
            image = image.filter(ImageFilter.GaussianBlur(float(operation[4:])))
        elif operation.startswith('jpeg'):
            stream = io.BytesIO()
            image.save(stream, format='JPEG', quality=int(operation[4:]), subsampling=0)
            stream.seek(0)
            with Image.open(stream) as decoded:
                image = decoded.convert('RGB')
    return image
