import pandas as pd
import numpy as np


class UmapProcessor:
    def __init__(self, models=None):
        self.path_main = None
        self.models = models

    def transform(self, data):
        data, metadata = self.preprocess(data)
        embedding = self._transform(data)
        return embedding, metadata

    def _transform(self, data):
        np.random.seed(1)
        embedding = self.models["nn_regression_model"].predict(data)
        return embedding

    def preprocess(self, data):
        assert self.models is not None, f"Firstly, load the model!"
        metadata = {}
        if type(data) is pd.DataFrame:
            data, metadata = self._preprocess_df(data)
        elif type(data) is np.ndarray:
            data = self._preprocess_ndarray(data)
        else:
            raise TypeError(f"Wrong data type {type(data)}, while accepted are pd.DataFrame, np.ndarray")
        return data, metadata

    def _preprocess_df(self, data):
        metadata = {}
        if 'features_to_take' in self.models:
            to_take = self.models["features_to_take"]
            for i in ['filename', 'class', 'origin']:
                if i not in to_take:
                    to_take.append(i)
            data = data[to_take]
        numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
        num_data = data.select_dtypes(include=numerics)
        if 'class' in data.columns.to_list(): metadata['class'] = data['class'].tolist()
        if 'origin' in data.columns.to_list(): metadata['origin'] = data['origin'].tolist()
        if 'filename' in data.columns.to_list(): metadata['filename'] = data['filename'].tolist()
        num_data = self._preprocess_ndarray(num_data)
        return num_data, metadata

    def _preprocess_ndarray(self, num_data):
        num_data = self._handle_dimensionality(num_data)
        selector = self.models['variance_selector']
        minmax = self.models['minmax_scaler']
        pca = self.models['pca']
        num_data = selector.transform(num_data)
        num_data = minmax.transform(num_data)
        num_data = pca.transform(num_data)
        return num_data

    @staticmethod
    def _handle_dimensionality(num_data):
        curr_shape = num_data.shape
        if len(curr_shape) < 2:
            num_data = num_data.reshape(1, -1)
        return num_data
