from circa.processing.UmapProcessor import UmapProcessor
from typing import Dict
import joblib

from circa.config import UMAP_NN_MODEL


class UmapProcessorFactory:
    def __init__(self, cache: Dict = None):
        if cache is None:
            self.models = joblib.load(UMAP_NN_MODEL)
        else:
            self.models = cache.get("umap_nn_model", joblib.load(UMAP_NN_MODEL))
        self.umap_processor = UmapProcessor(models=self.models)

    def transform(self, point_features):
        point_umap, metadata = self.umap_processor.transform(point_features)
        return point_umap