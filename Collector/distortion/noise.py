from .abstract import Abstract
import albumentations as A
import numpy as np


class AbstractNoise(Abstract):
    def set_params(self, temporal_mode='constant', **params):
        params['temporal_mode'] = temporal_mode
        super().set_params(**params)

    def apply_filter_frame(self, frame):

        frame = frame.copy()
        if self.temporal_mode == 'constant':
            return np.clip(frame + self.mask, 0, 1)

        return np.clip(self.filter(image=frame)['image'], 0, 1)

    def get_objective(self, trial, **rest):
        return super().get_objective(trial, **rest)


class UniformNoise(AbstractNoise):

    def make_mask(self):
        self.mask = np.random.rand(*self.shape)
        self.mask *= [self.delta_r, self.delta_g, self.delta_b]

    def set_params(self, delta_r=0, delta_g=0, delta_b=0, overlay='additive', temporal_mode='constant', *args, **kwargs):

        super().set_params(temporal_mode, **
                           dict(zip(['delta_r', 'delta_g', 'delta_b', 'overlay'], [delta_r, delta_g, delta_b, overlay])))

        # self.filter = A.transforms.AdditiveNoise(
            # noise_type='uniform', p=1.0, spatial_mode='per_pixel', noise_params={'ranges': [(-delta_r, delta_r), (-delta_g, delta_g), (-delta_b, delta_b)]})

        if self.temporal_mode == 'constant':
            self.make_mask()

    def apply_filter_frame(self, frame):
        if self.temporal_mode == 'per_frame':
            self.make_mask()
        if self.overlay == 'additive':
            return np.clip(frame + self.mask, 0, 1)
        if self.overlay == 'multiplicative':
            return frame * self.mask

    def get_params(self):
        return {s: self.__getattribute__(s) for s in ['temporal_mode', 'delta_r', 'delta_g', 'delta_b']}

    @staticmethod
    def get_params_info():
        info = {
            'overlay' : dict(type=str, range=['additive', 'multiplicative'], default='additive', info='Mode of overlaying noise over frame'),
            'temporal_mode': {'type': str, 'range': ['constant', 'per_frame'], 'info': 'Mode of applying noise. contant - one for all frames, per_frame - individual noise for each frame', 'default': 'per_frame'},
            'delta_r': {'type': float, 'range': [0, 1, None], 'info': 'Maximum deviation for red channel', 'default': 0.0},
            'delta_g': {'type': float, 'range': [0, 1, None], 'info': 'Maximum deviation for green channel', 'default': 0.0},
            'delta_b': {'type': float, 'range': [0, 1, None], 'info': 'Maximum deviation for blue channel', 'default': 0.0},
        }
        return info

class UniformConnectedNoise(UniformNoise):
    def set_params(self, delta=0, overlay='additive', temporal_mode='constant', *args, **kwargs):
        super().set_params(delta_b=delta, delta_g=delta, delta_r=delta,temporal_mode=temporal_mode,overlay=overlay, *args, **kwargs)

    def get_params(self):
        return {'temporal_mode' : self.temporal_mode, 'delta' : self.delta_b, 'overlay' : self.overlay}

    @staticmethod
    def get_params_info():
        info = {
            'overlay' : dict(type=str, range=['additive', 'multiplicative'], default='additive', info='Mode of overlaying noise over frame'),
            'temporal_mode': {'type': str, 'range': ['constant', 'per_frame'], 'info': 'Mode of applying noise. contant - one for all frames, per_frame - individual noise for each frame', 'default': 'per_frame'},
            'delta': {'type': float, 'range': [0, 1, None], 'info': 'Maximum deviation for each channel', 'default': 0.0},
        }
        return info

class GaussianNoise(AbstractNoise):

    def make_mask(self):
        self.mask = np.random.normal(loc=self.mean, scale=self.std, size=self.shape)

    def set_params(self, mean=0, std=1, overlay='additive', temporal_mode='constant', *args, **kwargs):

        super().set_params(temporal_mode, **
                           dict(zip(['mean', 'std', 'overlay'], [mean, std, overlay])))

        # self.filter = A.transforms.AdditiveNoise(
            # noise_type='uniform', p=1.0, spatial_mode='per_pixel', noise_params={'ranges': [(-delta_r, delta_r), (-delta_g, delta_g), (-delta_b, delta_b)]})

        if self.temporal_mode == 'constant':
            self.make_mask()

    def apply_filter_frame(self, frame):
        if self.temporal_mode == 'per_frame':
            self.make_mask()
        if self.overlay == 'additive':
            return np.clip(frame + self.mask, 0, 1)
        if self.overlay == 'multiplicative':
            return frame * self.mask

    def get_params(self):
        return {s: self.__getattribute__(s) for s in ['temporal_mode', 'delta_r', 'delta_g', 'delta_b']}

    @staticmethod
    def get_params_info():
        info = {
            'overlay' : dict(type=str, range=['additive', 'multiplicative'], default='additive', info='Mode of overlaying noise over frame'),
            'temporal_mode': {'type': str, 'range': ['constant', 'per_frame'], 'info': 'Mode of applying noise. contant - one for all frames, per_frame - individual noise for each frame', 'default': 'per_frame'},
            'mean': {'type': float, 'range': [-1, 1, None], 'info': 'mean', 'default': 0.0},
            'std': {'type': float, 'range': [0, 10, None], 'info': 'std', 'default': 1.0},
        }
        return info

class ShotNoise(AbstractNoise):

    def make_mask(self):
        mask = np.random.poisson(self.power, size=self.shape[:2])
        mask = (mask / mask.max()) > 0.5
        self.mask = np.random.randint(low=0, high=2, size=(self.shape)).astype(float) * mask[:,:,None]

    def set_params(self, power=0, overlay='maximum', temporal_mode='constant', *args, **kwargs):

        super().set_params(temporal_mode, **
                           dict(zip(['power', 'overlay'], [power, overlay])))

        # self.filter = A.transforms.AdditiveNoise(
            # noise_type='uniform', p=1.0, spatial_mode='per_pixel', noise_params={'ranges': [(-delta_r, delta_r), (-delta_g, delta_g), (-delta_b, delta_b)]})

        if self.temporal_mode == 'constant':
            self.make_mask()

    def apply_filter_frame(self, frame):
        if self.temporal_mode == 'per_frame':
            self.make_mask()
        if self.overlay == 'additive':
            return np.clip(frame + self.mask, 0, 1)
        if self.overlay == 'multiplicative':
            return frame * self.mask
        if self.overlay == 'maximum':
            return np.max([frame, self.mask], axis=0)

    def get_params(self):
        return {s: self.__getattribute__(s) for s in ['temporal_mode', 'power', 'overlay']}

    @staticmethod
    def get_params_info():
        info = {
            'overlay' : dict(type=str, range=['additive', 'multiplicative'], default='additive', info='Mode of overlaying noise over frame'),
            'temporal_mode': {'type': str, 'range': ['constant', 'per_frame'], 'info': 'Mode of applying noise. contant - one for all frames, per_frame - individual noise for each frame', 'default': 'per_frame'},
            'power': {'type': float, 'range': [0, 10, None], 'info': 'Power of noise', 'default': 0.0},
        }
        return info