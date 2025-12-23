from tools import *
from .abstract import Abstract


class ColorShift(Abstract):
    """
        Adds constant shift to each color
    """

    def set_params(self, r_shift=0, g_shift=0, b_shift=0, *args, **kwargs):
        self.r_shift = r_shift
        self.g_shift = g_shift
        self.b_shift = b_shift

    @staticmethod
    def get_params_info():
        info = {
            'r_shift': {'type': int, 'range': [-1, 1], 'info': "Added to the first (red,'default' : 0.0} chennel", 'default': 0.0},
            'g_shift': {'type': int, 'range': [-1, 1], 'info': "Added to the second (green,'default' : 0.0} chennel", 'default': 0.0},
            'b_shift': {'type': int, 'range': [-1, 1], 'info': "Added to the third (blue,'default' : 0.0} chennel", 'default': 0.0},
        }
        return info

    def apply_filter_frame(self, frame):
        frame2 = frame.copy()
        frame2[..., 0] += self.r_shift
        frame2[..., 1] += self.g_shift
        frame2[..., 2] += self.b_shift
        return frame2

    def get_objective(self, video_stream, needed_psnr):
        def func(trial):
            r_shift = trial.suggest_float('r_shift', -0.5, 0.5, log=False, step=None)
            g_shift = trial.suggest_float('g_shift', -0.5, 0.5, log=False, step=None)
            b_shift = trial.suggest_float('b_shift', -0.5, 0.5, log=False, step=None)
            self.set_params(r_shift, g_shift, b_shift)

        return func
