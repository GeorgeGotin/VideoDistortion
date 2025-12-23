# from .stupid import ColorShift
# from .abstract import Abstract
# from .spatter import Spatter
# from .blur import GaussianBlur, LensBlur
# from .noise import UniformNoise, GaussianNoise, UniformConnectedNoise, ShotNoise
# from .exposure import Exposure
# from .pixelation import Pixelation
# from .color_quantize import ColorQuantize
# from .jpeg import JPEG_compression
# from .compresion import CompressionH264, CompressionAV1
# from .time_shift import get_time_shift

class ZOO:
    def __init__(self):
        pass

    def __getitem__(self, key):
        match key:
            case 'abstract':
                from .abstract import Abstract
                return Abstract
            case 'spatter':
                from .spatter import Spatter
                return Spatter
            case 'color_shift':
                from .stupid import ColorShift
                return ColorShift
            case var if var in ['gaussian_blur', 'lens_blur']:
                from .blur import GaussianBlur, LensBlur
                return {'gaussian_blur':GaussianBlur, 'lens_blur':LensBlur}[var]
            case var if var in ['uniform_noise','gaussian_noise','uniform_connected_noise','shot_noise']:
                from .noise import UniformNoise,GaussianNoise,UniformConnectedNoise,ShotNoise
                return {'uniform_noise':UniformNoise,'gaussian_noise':GaussianNoise,'uniform_connected_noise':UniformConnectedNoise,'shot_noise':ShotNoise}[var]
            case 'exposure':
                from .exposure import Exposure
                return Exposure
            case 'pixelation':
                from .pixelation import Pixelation
                return Pixelation
            case var if var in ['color_quantize', 'bit_banding']:
                from .color_quantize import ColorQuantize, BitBanding
                return {'color_quantize' : ColorQuantize, 'bit_banding' : BitBanding}[var]
            case 'jpeg_compression':
                from .jpeg import JPEG_compression
                return JPEG_compression
            case var if var in ['h264','h265','av1']:
                from .compresion import CompressionH264,CompressionH265,CompressionAV1
                return {'h264':CompressionH264,'h265':CompressionH265,'av1':CompressionAV1}[var]
            case var if var in ['stuttering','block_stuttering']:
                from .stuttering import Stuttering,BlockStuttering
                return {'stuttering':Stuttering,'block_stuttering':BlockStuttering}[var]
            case 'shaking':
                from .shaking import Shaking
                return Shaking
            case s if s.startswith('time_shift'):
                from .time_shift import get_time_shift
                res = key.split(':')
                if len(res) == 2:
                    return get_time_shift(self[res[1]])
                else:
                    return get_time_shift(self[res[1]], int(res[2]))
            case _:
                raise KeyError(key)
    def keys(self):
        return [
        'abstract',
    'spatter',
    'color_shift',
    'gaussian_blur',
    'uniform_noise',
    'gaussian_noise',
    'uniform_connected_noise',
    'exposure',
    'shot_noise',
    'pixelation',
    'color_quantize',
    'bit_banding',
    'jpeg_compression',
    'lens_blur',
    'h264',
    'h265',
    'av1',
    'stuttering',
    'block_stuttering',
    'shaking',
    'time_shift:<filter_name>:[<number of anchors>]'
        ]


# distortion_zoo = {
#     'abstract': Abstract,
#     'spatter': Spatter,
#     'color_shift': ColorShift,
#     'gaussian_blur': GaussianBlur,
#     'uniform_noise': UniformNoise,
#     'gaussian_noise': GaussianNoise,
#     'uniform_connected_noise' : UniformConnectedNoise,
#     'exposure' : Exposure,
#     'shot_noise' : ShotNoise,
#     'pixelation' : Pixelation,
#     'color_quantize' : ColorQuantize,
#     'jpeg_compression' : JPEG_compression,
#     'lens_blur' : LensBlur,
#     'h264' : CompressionH264,
#     'av1' : CompressionAV1,
# }

distortion_zoo = ZOO()