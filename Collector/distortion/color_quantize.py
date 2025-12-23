from .abstract import Abstract
import numpy as np
from PIL import Image


class ColorQuantize(Abstract):
    def __init__(self, shape, eco=1):
        super().__init__(shape, eco)

    def set_params(self, colors=256, dither='No', *args, **kwargs):
        self.colors = colors
        self.dither = dither
        self.dither_mode = Image.Dither.FLOYDSTEINBERG if dither=='Yes' else Image.Dither.NONE

    def get_params(self):
        return {s: self.__getattribute__(s) for s in ['colors', 'dither']}

    def apply_filter_frame(self, frame):
        temp = Image.fromarray(np.uint8(frame*255)).quantize(self.colors, dither=self.dither_mode).convert('RGB')
        return np.asarray(temp) / 255
    
    def get_objective(self, trial, *args):
        return super().get_objective(trial, *args)

    @staticmethod
    def get_params_info():
        info = {
            'colors': {'type': int, 'range': [1, 256, 1], 'info': "number of colors", 'default': 256},
            'dither' : {'type' : str, 'range' : ['Yes', 'No'], 'info': "applying dithering", 'default': 'No'}
        }
        return info

class BitBanding(Abstract):
    """
        Adds constant shift to each color
    """

    def set_params(self, r_bits=8, g_bits=8, b_bits=8, *args, **kwargs):
        super().set_params(r_bits=r_bits,g_bits=g_bits,b_bits=b_bits)
        nbits_1 = np.array([r_bits,g_bits,b_bits])
        self.mask = ((1 << nbits_1) - 1) << (8 - nbits_1)

    @staticmethod
    def get_params_info():
        info = {
            'r_bits': {'type': int, 'range': [0, 8, 1], 'info': "Number of bits left from the red channel", 'default': 8},
            'g_bits': {'type': int, 'range': [0, 8, 1], 'info': "Number of bits left from the green channel", 'default': 8},
            'b_bits': {'type': int, 'range': [0, 8, 1], 'info': "Number of bits left from the blue channel", 'default': 8},
        }
        return info

    def apply_filter_frame(self, frame):
        return ((frame*255).astype(np.uint8) & self.mask) / 255

    def get_objective(self, video_stream, needed_psnr):
        def func(trial):
            r_shift = trial.suggest_float('r_shift', -0.5, 0.5, log=False, step=None)
            g_shift = trial.suggest_float('g_shift', -0.5, 0.5, log=False, step=None)
            b_shift = trial.suggest_float('b_shift', -0.5, 0.5, log=False, step=None)
            self.set_params(r_shift, g_shift, b_shift)

        return func
