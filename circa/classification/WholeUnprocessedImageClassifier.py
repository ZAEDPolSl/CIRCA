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
    WHOLE_UNPROCESSED_CNN_MODEL_PATH,
    WHOLE_UNPROCESSED_IMAGE_NETWORK_IMG_SIZE,
)
from skimage.color import rgb2gray

from .IClassifier import IClassifier
from typing import Dict


class WholeUnprocessedImageClassifier(IClassifier):
    def __init__(self, cache: Dict = None):
        if cache is None:
            self.build_model()
        else:
            if "whole_unprocessed_classifier" in cache.keys():
                self.model = cache["whole_unprocessed_classifier"]
            else:
                self.build_model()
        self.image_processor_whole = ImageProcessorFactory(False)

    def build_model(self, path=None):

        if path is None:
            path = WHOLE_UNPROCESSED_CNN_MODEL_PATH

        self.model = tf.keras.models.load_model(path)

    def preprocess(self, image):

        image = image - image.min()
        image = image / image.max()
        image = image * 255
        image = image.astype(np.uint8)

        image = image - image.min()
        image = image / image.max()

        if len(image.shape) == 2:
            image = cv2.resize(
                image,
                dsize=WHOLE_UNPROCESSED_IMAGE_NETWORK_IMG_SIZE,
                interpolation=cv2.INTER_CUBIC,
            )
        elif image.shape[2] == 3:
            image = rgb2gray(image)
            image = cv2.resize(
                image,
                dsize=WHOLE_UNPROCESSED_IMAGE_NETWORK_IMG_SIZE,
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            image = cv2.resize(
                image,
                dsize=WHOLE_UNPROCESSED_IMAGE_NETWORK_IMG_SIZE,
                interpolation=cv2.INTER_CUBIC,
            )

        image = np.expand_dims(image, axis=-1)

        return image

    def predict(self, image):

        image_preprocessed = self.preprocess(image.copy())
        image_preprocessed = image_preprocessed[np.newaxis, :, :]

        prediction = self.model.predict(image_preprocessed)[0]

        return prediction

    def log(self):
        pass
