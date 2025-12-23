from abc import ABC, abstractmethod
import numpy as np

class simple_iterator():
    def __init__(self, filt, video_stream):
        self.filt = filt
        self.params = filt.get_params()
        self.video_stream = video_stream
        self.shape = video_stream.shape
    def __len__(self):
        return len(self.video_stream)
    def __iter__(self):
        for frame in self.video_stream:
            self.filt.set_params(**self.params)
            yield self.filt.apply_filter_frame(frame)
        return StopIteration

class Abstract(ABC):
    def __init__(self, shape, eco=1):
        self.shape = shape
        self.eco = eco
        self.set_params()

    @abstractmethod
    def set_params(self, **params):
        '''
        Sets parameters for the filter.

        Args:
            filter: filter that is going to be applied to the rgb image
            params: dictionary to change the parameters.
        '''
        for key, value in params.items():
            self.__setattr__(key, value)
        return

    def get_params(self):
        '''
        Gets parameters for the filter.

        Returns:
            params: dictionary of the parameters.
        '''
        return {key : self.__getattribute__(key) for key in self.get_params_info().keys()}

    @abstractmethod
    def apply_filter_frame(self, frame):
        """
        Processes the given frame of video
        """
        pass

    def apply_filter_video(self, video_stream):
        """
        Proccess whole video
        """
        return np.stack(list(simple_iterator(self, video_stream)))

    def apply_filter(self, video_stream):
        """
        Processes the given video
        """
        if self.eco == 0:
            return self.apply_filter_video(video_stream)
        if self.eco == 1:
            return simple_iterator(self, video_stream)

    @abstractmethod
    def get_objective(self, trial, **rest):
        """
        runs optuna

        returns: best trial
        """
        pass

    def get_params_info():
        """
        Gets the parameters information and their ranges associated with the video processing.

        Returns:
            ParamsAndRange: dict, where keys are names of parameters and values are tuples of type, range of parameter and info.
        """
        return {}
