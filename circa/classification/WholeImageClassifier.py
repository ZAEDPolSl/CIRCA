import cv2
import numpy as np
import tensorflow as tf
from circa.processing.ImageProcessorFactory import (
    ImageProcessorFactory,
)
from circa.processing.preprocessing import (
    get_preprocessed_whole_image,
)
from circa.config import (
    WHOLE_CNN_MODEL_PATH,
    WHOLE_IMAGE_NETWORK_IMG_SIZE,
)
from skimage.color import rgb2gray

from .IClassifier import IClassifier
from typing import Dict


class WholeImageClassifier(IClassifier):
    def __init__(self, cache: Dict = None):
        if cache is None:
            self.build_model()
        else:
            if "whole_image_classifier" in cache.keys():
                self.model = cache["whole_image_classifier"]
            else:
                self.build_model()
        self.image_processor_whole = ImageProcessorFactory(False)
        self.image_processor_segmentation = ImageProcessorFactory(True)

    def build_model(self, path=None):

        if path is None:
            path = WHOLE_CNN_MODEL_PATH

        self.model = tf.keras.models.load_model(path)

    def preprocess(self, image, mask=None):

        if mask is None:
            image = get_preprocessed_whole_image(image)
        else:
            image, _ = self.image_processor_whole.process_for_classification(
                image, mask
            )

        if len(image.shape) == 3 and image.shape[2] == 3:
            image = rgb2gray(image)

        image = cv2.resize(
            image,
            dsize=WHOLE_IMAGE_NETWORK_IMG_SIZE,
            interpolation=cv2.INTER_CUBIC,
        )

        image = np.expand_dims(image, axis=-1)

        return image

    def predict(self, image, mask=None):

        image_preprocessed = self.preprocess(image, mask)
        image_preprocessed = image_preprocessed[np.newaxis, :, :, np.newaxis]

        prediction = self.model.predict(image_preprocessed)[0]

        return prediction

    def log(self):
        pass
