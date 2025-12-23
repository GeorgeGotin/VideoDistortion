# from .abstract import Abstract
import numpy as np
from PIL import Image
from io import BytesIO
from .abstract import Abstract

class JPEG_compression(Abstract):
    def __init__(self, shape, eco=1):
        super().__init__(shape, eco)

    def set_params(self, quality=85, *args, **kwargs):
        self.quality = quality

    def get_params(self):
        return {s: self.__getattribute__(s) for s in ['quality']}

    def apply_filter_frame(self, frame):
        img = Image.fromarray((255*frame).astype(np.uint8))
        io = BytesIO()
        img.save(io, format='JPEG', quality=self.quality)
        img = Image.open(io)
        return np.array(img).astype(float) / 255
    
    def get_objective(self, trial, *args):
        return super().get_objective(trial, *args)

    @staticmethod
    def get_params_info():
        info = {
            'quality': {'type': int, 'range': [1, 100, 1], 'info': "quality of compression", 'default': 85},
        }
        return info
