from .abstract import Abstract
import cv2


class Pixelation(Abstract):
    def __init__(self, shape, eco=1):
        super().__init__(shape, eco)

    def set_params(self, level=2, mode='mean', *args, **kwargs):
        self.level = level
        self.mode = mode

    def get_params(self):
        return {s: self.__getattribute__(s) for s in ['level', 'mode']}

    def apply_filter_frame(self, frame):
        height, width = (self.shape[0], self.shape[1])

        h, w = (int(height // self.level), int(width // self.level))

        temp = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)

        return cv2.resize(temp, (width, height), interpolation=cv2.INTER_NEAREST)
    
    def get_objective(self, trial, *args):
        return super().get_objective(trial, *args)

    @staticmethod
    def get_params_info():
        info = {
            'level': {'type': float, 'range': [1, 255, None], 'info': "level of pixelation", 'default': 2},
        }
        return info
