import pickle
from typing import Dict
import numpy as np
from circa.classification import (
    RadiomicsClassifier,
    SegmentedImageClassifier,
    WholeImageClassifier,
)
from circa.config import INTEGRATING_CLASSIFIER_PATH, SUBSET200_POLCOVID


class IntegratingClassifier:
    def __init__(self, cache: Dict = None):
        if cache is None:
            self.whole_cnn_model = WholeImageClassifier.WholeImageClassifier()
            self.segmented_cnn_model = (
                SegmentedImageClassifier.SegmentedImageClassifier()
            )
            self.radiomics_model = RadiomicsClassifier.RadiomicsClassifier()

            self.model = pickle.load(open(INTEGRATING_CLASSIFIER_PATH, "rb"))
        else:
            if "whole_image_classifier" in cache.keys():
                self.whole_cnn_model = cache["whole_image_classifier"]
            else:
                self.whole_cnn_model = (
                    WholeImageClassifier.WholeImageClassifier()
                )
            if "segmentation_network" in cache.keys():
                self.segmented_cnn_model = cache["segmentation_network"]
            else:
                self.segmented_cnn_model = (
                    SegmentedImageClassifier.SegmentedImageClassifier()
                )
            if "rad_model" in cache.keys():
                self.radiomics_model = cache["rad_model"]
            else:
                self.radiomics_model = (
                    RadiomicsClassifier.RadiomicsClassifier()
                )
            if "integrating_classifier" in cache.keys():
                self.model = cache["integrating_classifier"]
            else:
                self.model = pickle.load(
                    open(INTEGRATING_CLASSIFIER_PATH, "rb")
                )

    def predict(self, image):

        prediction_hull = self.segmented_cnn_model.predict(image)
        prediction_whole = self.whole_cnn_model.predict(image)
        prediction_radiomics = self.radiomics_model.predict(image)

        X = np.concatenate(
            (
                prediction_hull[1:],
                prediction_whole[1:],
                prediction_radiomics[1:],
            )
        ).reshape(1, -1)

        prediction = self.model.predict_proba(X)[0]

        return prediction
