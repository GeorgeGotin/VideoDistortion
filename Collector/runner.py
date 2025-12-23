import numpy as np
import distortion
import os

eco = 0

def calc_psnr(X, Y):
    if eco == 1:
        s = 0
        n = 0
        for x, y in zip(X, Y):
            s += ((x - y)**2).mean()
            n += 1
        return 10 * np.log10(n / s)

    return 10 * np.log10(1 / ((X - Y)**2).mean())

metrics = {'psnr' : calc_psnr}

def run_params(video_stream, filter_name, params_grid):
    global eco
    eco = 0
    shape = video_stream.shape
    filter_cls = distortion.distortion_zoo[filter_name]
    filt = filter_cls(shape, eco)
    metric = metrics['psnr']
    result = []
    for params in params_grid:
        filt.set_params(**params)
        filtered_video = np.stack(list(filter.apply_filter(video_stream)))
        params['metric'] = metric(video_stream, filtered_video)
        result.append(params)
    return result

    