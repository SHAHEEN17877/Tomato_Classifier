import os
from PIL import Image
import imghdr

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def validate_image(path):
    """Check if the image is valid and supported"""
    try:
        valid = imghdr.what(path)
        return valid in ALLOWED_EXTENSIONS
    except Exception as e:
        return False

def resize_image(image_path, max_size=(640, 640)):
    """Resize large images before inference (optional)"""
    img = Image.open(image_path)
    img.thumbnail(max_size)
    img.save(image_path)
    return image_path
