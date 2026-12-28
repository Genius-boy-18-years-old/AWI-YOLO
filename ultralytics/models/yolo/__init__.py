# Ultralytics AGPL-3.0 License - https://ultralytics.com/license

from . import detect, obb
from .model import YOLO

__all__ = ("YOLO", "detect", "obb")
