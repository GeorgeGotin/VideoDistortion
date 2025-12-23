from .abstract import Abstract
import numpy as np
import tempfile
from tools_io import *
from time import sleep

ffmpeg_path = '/home/gehrin/bin/ffmpeg'

class CompressionFFMPEG(Abstract):

    def set_params(self, method, crf=0, preset='medium', drop_errors=0, one_errors=0, inv_errors=0, **params):
        methods = {'h264' : 'libx264', 'h265' : 'libx265', 'av1' : 'libaom-av1'}
        self.method = methods[method]
        self.crf = crf
        self.preset = preset
        self.drop_errors = drop_errors
        self.one_errors = one_errors
        self.inv_errors = inv_errors

    def apply_filter_frame(self, frame):
        pass

    def apply_filter_video(self, video_stream):
        """
        Proccess whole video
        """
        return self.apply_filter(video_stream)

    def apply_filter(self, video_stream):
        """
        Processes the given video
        """
        h, w = video_stream.shape[-3:-1]
        fps = '25:1'
        y4m_file = tempfile.NamedTemporaryFile(suffix='.y4m')
        writer = y4m_writer(y4m_file.name, height=h, width=w, fps=fps)
        for frame in video_stream:
            writer.write_frame(frame)
        writer.close()

        mp4_file = tempfile.NamedTemporaryFile(suffix='.mp4')

        cmnd1 = f'{'/home/gehrin/bin/ffmpeg'} -y -i {y4m_file.name} -c:v {self.method}  -preset {self.preset} -crf {self.crf} -y -c:a copy {mp4_file.name} 2> /dev/null'
        cmnd2 = f'{'/home/gehrin/bin/ffmpeg'} -y -i {mp4_file.name} {y4m_file.name}'

        os.system(cmnd1)
        l_file = mp4_file.seek(0, 2)
        skip = 1000
        all_errors = self.drop_errors + self.one_errors + self.inv_errors

        if all_errors:
            mp4_copy_file = tempfile.NamedTemporaryFile(suffix='.mp4')
            cmnd3 = f'{'/home/gehrin/bin/ffmpeg'} -y -i {mp4_copy_file.name} -frames:v {len(video_stream)} {y4m_file.name}'

            attempts = 0
            while attempts < 10:
                os.system(f'cp {mp4_file.name} {mp4_copy_file.name}')
                idxs = np.random.randint(skip,l_file, all_errors)
                idxs.sort()
                mask = np.random.choice([0,1,-1],p=np.array([self.drop_errors, self.one_errors, self.inv_errors]) / all_errors, size=all_errors)
                for n_bit, typ in zip(idxs, mask):
                    n_byte = n_bit
                    mp4_file.seek(n_byte,0)
                    block = int.from_bytes(mp4_file.read(1))

                    # bit_mask = np.packbits(np.ones(8, dtype=bool))[0]
                    bit_mask = np.uint8(255)
                    if typ == 0:
                        print('Dropped')
                        block = block & (~bit_mask)
                    elif typ == 1:
                        print('Oned')
                        block = block | bit_mask
                    else:
                        print('Inverted')
                        block = block ^ bit_mask
                    
                    mp4_copy_file.seek(n_byte,0)
                    mp4_copy_file.write(int(block).to_bytes(1))
                attempts += 1
                print(f'Attempt number {attempts}')
                try :
                    assert os.system(cmnd3) == 0
                    reader = y4m_reader(y4m_file, needed_number=len(video_stream))
                    mp4_file.close()
                    mp4_copy_file.close()
                    break
                except:
                    pass
            else:
                os.system(cmnd2)
                reader = y4m_reader(y4m_file, needed_number=len(video_stream))
                mp4_file.close()
        else:
            os.system(cmnd2)
            reader = y4m_reader(y4m_file, needed_number=len(video_stream))
            mp4_file.close()

        if self.eco == 0:
            reader = np.stack(list(reader))
            y4m_file.close()
            return reader
        else:
            return reader

            

    def get_objective(self, trial, **rest):
        """
        runs optuna

        returns: best trial
        """
        pass

    @staticmethod
    def get_params_info():
        """
        Gets the parameters information and their ranges associated with the video processing.

        Returns:
            ParamsAndRange: dict, where keys are names of parameters and values are tuples of type, range of parameter and info.
        """
        info = {
            'crf' : {'type' : int, 'range' : [0 ,51, 1], 'default' : 0, 'info' : 'crf'},
            'preset' : {'type' : str, 'range' : ['ultrafast','superfast','veryfast','faster','fast','medium','slow','slower','veryslow'], 'default' : 'medium', 'info' : 'preset'},
            'drop_errors' : {'type' : int, 'range' : [0,100,1], 'default':0,'info':'number of drop-byte errors'},
            'one_errors' : {'type' : int, 'range' : [0,100,1], 'default':0,'info':'number of one-byte errors'},
            'inv_errors' : {'type' : int, 'range' : [0,100,1], 'default':0,'info':'number of inversion-byte errors'},
        }
        return info

class CompressionH264(CompressionFFMPEG):

    def set_params(self, crf=23, preset='medium', drop_errors=0, one_errors=0, inv_errors=0, **params):
        super().set_params('h264', crf, preset, drop_errors, one_errors, inv_errors)

    @staticmethod
    def get_params_info():
        """
        Gets the parameters information and their ranges associated with the video processing.

        Returns:
            ParamsAndRange: dict, where keys are names of parameters and values are tuples of type, range of parameter and info.
        """
        info = super(CompressionH264,CompressionH264).get_params_info()
        info['crf']['default'] = 23
        return info

class CompressionH265(CompressionFFMPEG):

    def set_params(self, crf=28, preset='medium', drop_errors=0, one_errors=0, inv_errors=0, **params):
        super().set_params('h265', crf, preset, drop_errors, one_errors, inv_errors)

    @staticmethod
    def get_params_info():
        """
        Gets the parameters information and their ranges associated with the video processing.

        Returns:
            ParamsAndRange: dict, where keys are names of parameters and values are tuples of type, range of parameter and info.
        """
        info = super(CompressionH265,CompressionH265).get_params_info()
        info['crf']['default'] = 28
        return info

class CompressionAV1(CompressionFFMPEG):

    def set_params(self, crf=35, preset=10, drop_errors=0, one_errors=0, inv_errors=0, **params):
        super().set_params('av1', crf, preset, drop_errors, one_errors, inv_errors)

    @staticmethod
    def get_params_info():
        """
        Gets the parameters information and their ranges associated with the video processing.

        Returns:
            ParamsAndRange: dict, where keys are names of parameters and values are tuples of type, range of parameter and info.
        """
        info = super(CompressionAV1, CompressionAV1).get_params_info()
        info['crf']['range'] = [0,63,1]
        info['crf']['default'] = 22

        info['preset']['range'] = [0,12,1]
        info['preset']['default'] = 10
        
        return info
