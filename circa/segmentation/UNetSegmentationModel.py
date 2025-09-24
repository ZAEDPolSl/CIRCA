from circa.processing.ImageProcessorFactory import (
    ImageProcessorFactory,
)
from circa.config import SEGMENTATION_MODEL_PATH
from tensorflow.keras.models import load_model
import numpy as np
import skimage.morphology as morph
from skimage import measure
import cv2
from scipy.ndimage.morphology import binary_fill_holes
from typing import Dict


class UNetSegmentationModel:
    def __init__(self, cache: Dict = None):
        self.image_processor_whole = ImageProcessorFactory(False)
        if cache is None:
            self.model = load_model(
                SEGMENTATION_MODEL_PATH,
                compile=False,
            )
        else:
            if "segmentation_network" in cache.keys():
                self.model = cache["segmentation_network"]
            else:
                self.model = load_model(
                    SEGMENTATION_MODEL_PATH,
                    compile=False,
                )

    def fix_dims(self, image):
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=0)
            image = np.expand_dims(image, axis=-1)
        return image

    def standardize(self, X, mean=0.5802127, st_deviation=0.288578):
        X = (X - mean) / st_deviation
        return X

    def retain_big_objects(self, mask, number=2, return_regions=False):
        labels_mask = measure.label(mask)
        regions = measure.regionprops(labels_mask)
        if len(regions) > 1:
            regions.sort(key=lambda x: x.area, reverse=True)
            for rg in regions[number:]:
                labels_mask[rg.coords[:, 0], rg.coords[:, 1]] = 0
            regions = regions[:number]
        labels_mask[labels_mask != 0] = 1

        if return_regions:
            return labels_mask, regions
        return labels_mask

    def smoothen(self, image):
        im_arr_morph = image.copy()
        im_arr_morph = morph.area_opening(im_arr_morph)
        im_arr_morph = morph.area_closing(im_arr_morph)
        # im_hull = morph.convex_hull_object(im_arr_morph)
        im_arr_morph = binary_fill_holes(im_arr_morph)
        return im_arr_morph

    def binarize(self, Ypred):
        Ypred[Ypred > 0.5] = 1
        Ypred[Ypred < 0.5] = 0
        return Ypred

    def extract_lungs(self, image, mask, save_path=None):
        new_image = image * mask
        if save_path is not None:
            cv2.imwrite(save_path, new_image)
        return new_image

    def postprocess(self, mask):
        mask = mask.astype("uint8")
        mask[0, :, :, 0], reg = self.retain_big_objects(
            mask[0, :, :, 0], return_regions=True
        )
        mask[0, :, :, 0] = self.smoothen(mask[0, :, :, 0])
        mask[0, :, :, 0] = self.binarize(mask[0, :, :, 0])
        return mask, reg

    def preprocess(self, image):
        image = self.image_processor_whole.process_for_segmentation(
            image.copy(), enhance=True
        )

        image_original = image.copy()

        image = self.standardize(image)
        image = self.fix_dims(image)

        return image_original, image

    def predict(self, image):

        image_original, image = self.preprocess(image)

        mask = self.model.predict(image)
        mask, reg = self.postprocess(mask)
        image_segmented = self.extract_lungs(image_original, mask[0, :, :, 0])

        return image_segmented, mask
