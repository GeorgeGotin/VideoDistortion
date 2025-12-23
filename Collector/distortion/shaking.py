from .abstract import Abstract
import numpy as np
import scipy
import cv2

class spline:
    def __init__(self, xs, v0 = None, a0 = None):
        self.xs = xs
        self.a0 = a0 if a0 else np.zeros_like(xs[0])
        self.v0 = v0 if v0 else np.zeros_like(xs[0])
        M_x = np.array([
            [-0.5, -1, -1, 1],
            [ 0.5,  0,  0, 0],
            [   0,  1,  0, 0],
            [   0,  0,  1, 0]])
        M_x = np.array([
            [0,  0,  0, 0],
            [0, -1, -1, 1],
            [0,  1,  0, 0],
            [0,  0,  1, 0]])
        d = np.array([
            [0, 0, 0, 0],
            [3, 0, 0, 0],
            [0, 2, 0, 0],
            [0, 0, 1, 0]
        ])

        M_v = d @ M_x
        M_a = d @ M_v
        M_v = M_v.sum(0)
        M_a = M_a.sum(0)
        self.M_x = M_x
        self.M_v = M_v
        self.M_a = M_a
        self.f = lambda t : np.array([t**3, t**2, t, 1])

    def __iter__(self):
        x0 = self.xs[0]
        v = self.v0
        a = self.a0
        for x1 in self.xs[1:]:
            p0 = np.stack([a, v, x0, x1])
            yield lambda t : np.einsum('i,ij,j...->...', self.f(t), self.M_x, p0)
            v = self.M_v @ p0
            a = self.M_a @ p0
            x0 = x1
        return StopIteration

class time_shift_iterator():
    def __init__(self, filt, video_stream):
        self.filt = filt
        self.params = filt.get_params()
        self.video_stream = video_stream
    def __iter__(self):
        for idx, frame in enumerate(self.video_stream):
            self.filt.set_params(**self.params)
            self.filt.length = len(self.video_stream)
            yield self.filt.apply_filter_frame(frame, idx)
        return StopIteration

class Shaking(Abstract):
    def __init__(self, shape, eco=1):
        super().__init__(shape, eco)
        self.prev_frame = np.zeros(shape)
        self.wait = 0

    def set_params(self, scale=1.0, m=5, n=100, *args, **kwargs):
        self.scale = scale
        self.m = m
        self.n = n

        h,w = self.shape[-3:-1]

        max_delta = np.array([h//scale - h, w//scale - w]) / 2
        c0 = np.array([h//scale,w//scale]) / 2

        x_rand = np.clip(np.random.normal(0,1/3,(m,2)), -1, 1)
        # x_rand = 2 * np.random.random((m,2)) - 1
        xs = x_rand * max_delta


        s = spline(xs)
        xt = np.concat([[f(t) for t in np.linspace(0,1,n)] for f in s])
        xt = np.clip(xt, a_min = -max_delta[None,:], a_max = max_delta[None,:])
        mask = (xt[1:] == xt[:-1]).all(axis=1)
        xt = np.concat([xt[:1],xt[1:][~mask]])
        f = scipy.interpolate.interp1d(np.linspace(0,1,len(xt)), xt, axis=0)
        self.func = f

    def get_params(self):
        return {s: self.__getattribute__(s) for s in ['scale', 'm', 'n']}

    def apply_filter_frame(self, frame, i=0):
        h,w = self.shape[-3:-1]
        scale = self.scale
        c0 = np.array([h//scale,w//scale]) / 2
        scale = self.scale
        res = cv2.resize(frame, dsize=(int(w/scale), int(h/scale)), interpolation=cv2.INTER_CUBIC)
        c = c0 + self.func(i / self.length)

        l, r = max(int(c[0] - h / 2), 0), max(int(c[1] - w / 2),0)

        new_frame = res[l : l + h, r : r + w]
            
        return new_frame
    
    def apply_filter_video(self, video_stream):
        """
        Proccess whole video
        """
        return np.stack(list(time_shift_iterator(self, video_stream)))

    def apply_filter(self, video_stream):
        """
        Processes the given video
        """
        if self.eco == 0:
            return self.apply_filter_video(video_stream)
        if self.eco == 1:
            return time_shift_iterator(self, video_stream)
    
    def get_objective(self, trial, *args):
        return super().get_objective(trial, *args)

    @staticmethod
    def get_params_info():
        info = {
            'scale' : {'type': float, 'range': [0, 1, None], 'info': "Probability of stuttering for frame", 'default': 0.0},
            'm' : {'type': int, 'range': [0, 100, None], 'info': "Length of stuttering", 'default':0},
            'n' : {'type': int, 'range': [0, 100, None], 'info': "Length of stuttering", 'default':0}
        }
        return info



class SinShaking(Abstract):
    def __init__(self, shape, eco=1):
        super().__init__(shape, eco)
        self.prev_frame = np.zeros(shape)
        self.wait = 0

    def set_params(self, scale=1.0, mx=5, my=5, *args, **kwargs):
        self.scale = scale
        self.mx = mx
        self.my = my

        h,w = self.shape[-3:-1]

        max_delta = np.array([h//scale - h, w//scale - w]) / 2
        c0 = np.array([h//scale,w//scale]) / 2

        theta_x = np.random.random((mx)) * 2*pi
        theta_y = np.random.random((my)) * 2*pi
        c_x = np.random.random((mx)) * max_delta[0]
        c_y = np.random.random((mx)) * max_delta[1]

        # x_rand = np.clip(np.random.normal(0,1/3,(m,2)), -1, 1)
        # x_rand = 2 * np.random.random((m,2)) - 1
        # xs = x_rand * max_delta


        s = spline(xs)
        xt = np.concat([[f(t) for t in np.linspace(0,1,n)] for f in s])
        xt = np.clip(xt, a_min = -max_delta[None,:], a_max = max_delta[None,:])
        mask = (xt[1:] == xt[:-1]).all(axis=1)
        xt = np.concat([xt[:1],xt[1:][~mask]])
        f = scipy.interpolate.interp1d(np.linspace(0,1,len(xt)), xt, axis=0)

        f = lambda t : t

        self.func = f

    def get_params(self):
        return {s: self.__getattribute__(s) for s in ['scale', 'm', 'n']}

    def apply_filter_frame(self, frame, i=0):
        h,w = self.shape[-3:-1]
        scale = self.scale
        c0 = np.array([h//scale,w//scale]) / 2
        scale = self.scale
        res = cv2.resize(frame, dsize=(int(w/scale), int(h/scale)), interpolation=cv2.INTER_CUBIC)
        c = c0 + self.func(i / self.length)

        l, r = max(int(c[0] - h / 2), 0), max(int(c[1] - w / 2),0)

        new_frame = res[l : l + h, r : r + w]
            
        return new_frame
    
    def apply_filter_video(self, video_stream):
        """
        Proccess whole video
        """
        return np.stack(list(time_shift_iterator(self, video_stream)))

    def apply_filter(self, video_stream):
        """
        Processes the given video
        """
        if self.eco == 0:
            return self.apply_filter_video(video_stream)
        if self.eco == 1:
            return time_shift_iterator(self, video_stream)
    
    def get_objective(self, trial, *args):
        return super().get_objective(trial, *args)

    @staticmethod
    def get_params_info():
        info = {
            'scale' : {'type': float, 'range': [0, 1, None], 'info': "Probability of stuttering for frame", 'default': 0.0},
            'm' : {'type': int, 'range': [0, 100, None], 'info': "Length of stuttering", 'default':0},
            'n' : {'type': int, 'range': [0, 100, None], 'info': "Length of stuttering", 'default':0}
        }
        return info