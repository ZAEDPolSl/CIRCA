import logging
import pickle

from circa.classification import ClassifierFactory
from circa.ClassifierUtils import segment
from circa.processing import ImageProcessorFactory
from circa.extraction.RadiomicFeaturesExtractorFactory import (
    RadiomicFeaturesExtractorFactory,
)
from circa.config import (
    RADIOMICS_MODEL_PATH,
    RADIOMICS_SCALER_PATH,
    SEGMENTATION_MODEL_PATH,
    SUBSET200_POLCOVID,
)
from tensorflow.keras.models import load_model
from typing import Dict

logging.basicConfig(level=logging.DEBUG)


class RadiomicsClassifier:
    def __init__(self, cache: Dict = None):
        if cache is None:
            self.scaler_radiomics = pickle.load(
                open(RADIOMICS_SCALER_PATH, "rb")
            )
            self.radiomics_model = load_model(RADIOMICS_MODEL_PATH)
            self.segmentation_network = load_model(
                SEGMENTATION_MODEL_PATH,
                compile=False,
            )
            self.classifier_whole = ClassifierFactory.get_classifier(False)
        else:
            if "rad_scaler" in cache.keys():
                self.scaler_radiomics = cache["rad_scaler"]
            else:
                self.scaler_radiomics = pickle.load(
                    open(RADIOMICS_SCALER_PATH, "rb")
                )
            if "rad_model" in cache.keys():
                self.radiomics_model = cache["rad_model"]
            else:
                self.radiomics_model = load_model(RADIOMICS_MODEL_PATH)
            if "segmentation_network" in cache.keys():
                self.segmentation_network = cache["segmentation_network"]
            else:
                self.segmentation_network = load_model(
                    SEGMENTATION_MODEL_PATH,
                    compile=False,
                )
            if "whole_image_classifier" in cache.keys():
                self.classifier_whole = cache["whole_image_classifier"]
            else:
                self.classifier_whole = ClassifierFactory.get_classifier(False)

        self.image_processor_whole = ImageProcessorFactory(False)
        self.radiomic_features_extractor = RadiomicFeaturesExtractorFactory()

    def get_radiomic_features(self, raw_image, mask=None):

        if mask is None:
            image_for_segm = (
                self.image_processor_whole.process_for_segmentation(
                    raw_image, enhance=True
                )
            )
            _, mask, _ = segment(image_for_segm, self.segmentation_network)

            mask = mask[0, :, :, 0]

        image_rad_prepared = (
            self.image_processor_whole.process_for_segmentation(
                raw_image, enhance=False, negative=False
            )
        )
        features = (
            self.radiomic_features_extractor.predict(
                image_rad_prepared, mask, True
            )
        )

        return features

    def predict(self, raw_image, mask=None):

        features = self.get_radiomic_features(raw_image, mask=mask)

        feat = features.loc[:, SUBSET200_POLCOVID].values
        features_scaled = self.scaler_radiomics.transform(feat)
        prediction_radiomics = self.radiomics_model.predict(features_scaled)[0]

        return prediction_radiomics
