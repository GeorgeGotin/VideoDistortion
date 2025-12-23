from .abstract import Abstract
import albumentations as A
import numpy as np

class GaussianBlur(Abstract):
    def __init__(self, shape, eco=1):
        super().__init__(shape, eco)
        self.ksize = 1
        self.sigma = 1
        self.filter = A.gaussian_blur

    def set_params(self, ksize=15, sigma=5, *args, **kwargs):
        self.ksize = ksize
        self.sigma = sigma

    def get_params(self):
        return {s: self.__getattribute__(s) for s in ['ksize', 'sigma']}

    def apply_filter_frame(self, frame):
        frame = frame.copy()
        return self.filter(frame, ksize=int(self.ksize), sigma=self.sigma)

    def get_objective(self, trial, **rest):
        return super().get_objective(trial, **rest)
    
    def suggester(self, trial):
        ksize = trial.suggest_int('ksize', )

    @staticmethod
    def get_params_info():
        info = {
            'ksize': {'type': int, 'range': [1, 51, 2], 'info': "kernel size of filter", 'default': 15},
            'sigma': {'type': float, 'range': [0, 51, None], 'info': "sigma value of filter", 'default': 5},
        }
        return info


from numpy.fft import *

def fourier_transform(h, shape, axes=(0,1)):
    shape = np.array(shape) - h.shape
    h = np.pad(h, [((w+1)//2,w//2) for w in shape])
    return fft2(ifftshift(h, axes=axes), axes=axes)

def apply_kernel(img, h, axes=(0,1)):
    G = fourier_transform(img, img.shape,axes)
    H = fourier_transform(h, img.shape, axes)

    F = G*H
    f = abs(fftshift(ifft2(F, axes=axes), axes=axes))
    return f

def circle_mask(radius):
    d = np.ceil(2 * radius + 1).astype(int)
    h,w = d,d
    X, Y = np.ogrid[:d,:d]
    mask = np.sqrt((X - d/2)**2 + (Y-d/2)**2)**0.5 < radius
    return mask / mask.sum()

class LensBlur(Abstract):
    def set_params(self, radius=50):
        self.radius = radius
        self.__mask = circle_mask(radius)

    def apply_filter_frame(self, frame):
        mask = np.tile(self.__mask[:,:,None], (1,1,3))
        return apply_kernel(frame, mask)

    # def apply_filter_video(self, video):
    #     if not isinstance(video, np.ndarray):
    #         video = np.stack(list(video))

        # n,h,w,c = video.shape
        # mask = np.tile(self.__mask[None,:,:,None], (n,1,1,c))
        # return apply_kernel(video, mask, axes=(1,2))
    
    @staticmethod
    def get_params_info():
        info = {
            'radius' : {'type' : float, 'range' : [0, 51, None], 'info' : 'radius of kernel', 'default' : 100}
        }
        return info
        
    def get_objective(self):
        pass