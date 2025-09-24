import os
import unittest

import cv2
import numpy as np
import tensorflow as tf
from circa.processing.ImageProcessorFactory import (
    ImageProcessorFactory,
)
from circa.processing.preprocessing import (
    get_preprocessed_segmented_image,
)
from circa.config import (
    SEGMENTED_CNN_MODEL_PATH,
    SEGMENTED_IMAGE_NETWORK_IMG_SIZE,
)
from skimage.color import rgb2gray

from .IClassifier import IClassifier
from typing import Dict


class SegmentedImageClassifier(IClassifier):
    def __init__(self, cache: Dict = None):
        if cache is None:
            self.build_model()
        else:
            if "segmented_image_classifier" in cache.keys():
                self.model = cache["segmented_image_classifier"]
            else:
                self.build_model()
        self.image_processor_segmentation = ImageProcessorFactory(True)
        self.image_processor_whole = ImageProcessorFactory(False)

    def build_model(self, path=None):

        if path is None:
            path = SEGMENTED_CNN_MODEL_PATH

        self.model = tf.keras.models.load_model(path)

    def preprocess(self, image, mask=None):

        if mask is not None:
            image, _ = (
                self.image_processor_segmentation.process_for_classification(
                    image.copy(), mask
                )
            )
        else:
            image = get_preprocessed_segmented_image(image.copy())

        if len(image.shape) == 3 and image.shape[2] == 3:
            image = rgb2gray(image)

        image = cv2.resize(
            image,
            dsize=SEGMENTED_IMAGE_NETWORK_IMG_SIZE,
            interpolation=cv2.INTER_CUBIC,
        )

        image = np.expand_dims(image, axis=-1)

        return image

    def predict(self, raw_image, mask=None):

        image_preprocessed = self.preprocess(raw_image, mask)
        image_preprocessed = image_preprocessed[np.newaxis, :, :, np.newaxis]
        prediction = self.model.predict(image_preprocessed)[0]

        return prediction

    def log(self):
        pass
