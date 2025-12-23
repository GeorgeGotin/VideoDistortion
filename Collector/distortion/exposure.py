from .abstract import Abstract
import skimage.exposure


class Exposure(Abstract):
    def __init__(self, shape, eco=1):
        super().__init__(shape, eco)

    def set_params(self, mean=127, std=127, *args, **kwargs):
        self.mean = mean
        self.std = std
        self.min = max(mean - std, 0)
        self.max = min(mean + std, 255)

    def get_params(self):
        return {s: self.__getattribute__(s) for s in ['mean', 'std']}

    def apply_filter_frame(self, frame):
        return (((frame - frame.min()) / (frame.max() - frame.min()) * (self.max - self.min) + self.min)) / 255

    @staticmethod
    def get_params_info():
        info = {
            'mean': {'type': int, 'range': [0, 255, 1], 'info': "kernel size of filter", 'default': 127},
            'std': {'type': int, 'range': [0, 255, 1], 'info': "sigma value of filter", 'default': 127},
        }
        return info
    
    def get_objective(self, *args, **kwargs):
        pass
