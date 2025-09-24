import logging

from circa.superresolution.ISR.models import RRDN
from circa.superresolution.ISR.predict import Predictor
from typing import Dict

from circa.config import (
    SUPERRESOLUTION_MODEL_PATH,
)

logging.basicConfig(level=logging.DEBUG)


class SRClassifier:
    def __init__(self, cache: Dict = None):
        if cache is None:
            self.superresolution_model = RRDN(
                arch_params={
                    "C": 4,
                    "D": 3,
                    "G": 64,
                    "G0": 64,
                    "T": 10,
                    "x": 2,
                },
                patch_size=100,
            )

            self.predictor = Predictor(
                weights_path=SUPERRESOLUTION_MODEL_PATH,
                model=self.superresolution_model,
            )
        else:
            if "superresolution_model" in cache.keys():
                self.superresolution_model = cache["superresolution_model"]
            else:
                self.superresolution_model = RRDN(
                    arch_params={
                        "C": 4,
                        "D": 3,
                        "G": 64,
                        "G0": 64,
                        "T": 10,
                        "x": 2,
                    },
                    patch_size=100,
                )
            if "superresolution_predictor" in cache.keys():
                self.predictor = cache["superresolution_predictor"]
            else:
                self.predictor = Predictor(
                    weights_path=SUPERRESOLUTION_MODEL_PATH,
                    model=self.superresolution_model,
                )

    def predict(self, raw_image):

        return self.predictor.predict(raw_image)
