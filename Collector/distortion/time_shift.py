from .abstract import Abstract
import typing
import numpy as np
import itertools
import scipy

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

def interp_dec(func):
    def wrapper(arr, p, typ, rang):
        res = func(arr, p)
        if rang[-1] is not None:
            res = np.round((res - rang[0]) / rang[-1]) * rang[-1] + rang[0]
        res = np.clip(res, rang[0], rang[1])
        if typ == int:
            res = int(np.round(res))
        return res
    return wrapper

@interp_dec
def linear(arr, p):
    return scipy.interpolate.interp1d(np.linspace(0,1,len(arr)), arr)(p)

@interp_dec
def quadratic(arr, p):
    return scipy.interpolate.interp1d(np.linspace(0,1,len(arr)), arr, 'quadratic')(p)


@interp_dec
def cubic(arr, p):
    return scipy.interpolate.interp1d(np.linspace(0,1,len(arr)), arr, 'cubic')(p)


def spline(k):
    @interp_dec
    def func(arr, p):
        return scipy.interpolate.make_interp_spline(np.linspace(0,1,len(arr)), arr, k=k)(p)
    return func

def get_time_shift(filter_class, number_anchors=3):

    class TimeShift(Abstract):
        filter_cls = filter_class
        n_anchors = number_anchors
        def __init__(self, shape, eco=1):
            self.shape = shape
            self.eco = eco
            self.filt = self.filter_cls(shape, eco)

        def set_params(self, interpolation='linear', **kwargs):
            self.interpolation = interpolation
            info = self.filter_cls.get_params_info()
            self.interp_params = {}
            self.static_params = {}
            self.orders = {}

            self.skip = False
            for key in info.keys():
                if info[key]['type'] == str:
                    self.static_params[key] = kwargs.get(key, info[key]['default'])
                else:
                    order = kwargs.get(f'{key}_order', ','.join(map(str,range(__class__.n_anchors))))
                    order = list(map(
                        lambda s:list(map(int, list(s.split(',')))),
                        order.split(';')
                    ))
                    self.orders[key] = order
                    self.interp_params[key] = [info[f'{key}']['default']] * __class__.n_anchors
                    for i in range(self.n_anchors):
                        self.interp_params[key][i] = kwargs.get(f'{key}_{i}', info[f'{key}']['default'])

                    self.skip = self.skip or not self.check(self.interp_params[key], self.orders[key])
                    
            self.length = 1
            if interpolation == 'linear':
                self.interp_function = linear
            elif interpolation == 'quadratic':
                self.interp_function = quadratic
            elif interpolation == 'cubic':
                self.interp_function = cubic
            elif interpolation.startswith('spline'):
                self.interp_function = spline(int(interpolation))
            else:
                raise ValueError(f'{interpolation} function not found')
        
        def get_params(self):
            params = {'interpolation' : self.interpolation}
            params.update(self.static_params)
            for key, value in self.interp_params.items():
                for i, s in enumerate(value):
                    params[f'{key}_{i}'] = s

            for key, value in self.orders.items():
                params[f'{key}_order'] = ';'.join(map(lambda x: ','.join(map(str, x)), value))

            return params

        @staticmethod 
        def check(arr, order):
            skip = False
            for l_idx, r_idx in itertools.pairwise(order):
                for l, r in itertools.product(l_idx, r_idx):
                    skip = skip or not (arr[l] <= arr[r])
            return skip

        def apply_filter_frame(self, frame, i=0):
            if self.skip:
                return frame

            p = i / self.length

            info = __class__.filter_cls.get_params_info()

            params = {}
            for key in self.interp_params.keys():
                params[key] = self.interp_function(self.interp_params[key], p, info[key]['type'], info[key]['range'])
            params.update(self.static_params)

            self.filt.set_params(**params)
            return self.filt.apply_filter_frame(frame)
        
        def apply_filter_video(self, video_stream):
            """
            Proccess whole video
            """
            return np.stack(list(time_shift_iterator(self, video_stream)))

        def apply_filter(self, video_stream):
            """
            Processes the given video
            """
            if self.skip:
                return video_stream
            if self.eco == 0:
                return self.apply_filter_video(video_stream)
            if self.eco == 1:
                return time_shift_iterator(self, video_stream)

        def get_objective(self, **rest):
            pass

        @staticmethod
        def get_params_info():
            """
            Gets the parameters information and their ranges associated with the video processing.

            Returns:
                ParamsAndRange: dict, where keys are names of parameters and values are tuples of type, range of parameter and info.
            """
            info = {
                    'interpolation' : {'type' : str, 'range' : ['linear'], 'info' : "interpolation mode", 'default' : 'linear'},
                    }
            filt_info = __class__.filter_cls.get_params_info()
            for key in filt_info.keys():
                if filt_info[key]['type'] == str:
                    info[key] = filt_info[key]
                else:
                    info[f'{key}_order'] = {'type' : str, 'range' : ['[[,];]'], 'info' : 'order of args', 'default' : ','.join(map(str,range(__class__.n_anchors)))}
                    for i in range(__class__.n_anchors):
                        info[f'{key}_{i}'] = filt_info[key]
            return info

    return TimeShift

if __name__ == '__main__':
    filter_cls = get_time_shift(distortion.distortion_zoo['exposure'])
    info = filter_cls.get_params_info()
    info