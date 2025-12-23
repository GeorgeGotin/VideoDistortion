from .abstract import Abstract
import cv2
import numpy as np


class Stuttering(Abstract):
    def __init__(self, shape, eco=1):
        super().__init__(shape, eco)
        self.prev_frame = np.zeros(shape)

    def set_params(self, p=0, *args, **kwargs):
        self.p = p

    def get_params(self):
        return {s: self.__getattribute__(s) for s in ['p']}

    def apply_filter_frame(self, frame):
        if np.random.binomial(1, self.p):
            return self.prev_frame
        self.prev_frame = frame
        return frame
    
    def get_objective(self, trial, *args):
        return super().get_objective(trial, *args)

    @staticmethod
    def get_params_info():
        info = {
            'p': {'type': float, 'range': [0, 1, None], 'info': "Probability of stuttering for frame", 'default': 0.0},
        }
        return info


class BlockStuttering(Abstract):
    def __init__(self, shape, eco=1):
        super().__init__(shape, eco)
        self.prev_frame = np.zeros(shape)
        self.wait = 0

    def set_params(self, p=0, l=0, *args, **kwargs):
        self.p = p
        self.l = l

    def get_params(self):
        return {s: self.__getattribute__(s) for s in ['p', 'l']}

    def apply_filter_frame(self, frame):
        if self.wait:
            self.wait -= 1
            return self.prev_frame

        if np.random.binomial(1, self.p):
            self.wait = np.random.randint(1,self.l)
            self.prev_frame = frame
            return self.prev_frame
            
        return frame
    
    def get_objective(self, trial, *args):
        return super().get_objective(trial, *args)

    @staticmethod
    def get_params_info():
        info = {
            'p' : {'type': float, 'range': [0, 1, None], 'info': "Probability of stuttering for frame", 'default': 0.0},
            'l' : {'type': int, 'range': [0, 100, None], 'info': "Length of stuttering", 'default':0}
        }
        return info