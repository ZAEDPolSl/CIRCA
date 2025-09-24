import cv2
import numpy as np
import pandas as pd
from typing import Dict
import tensorflow as tf

from skimage import measure
from skimage.color import rgb2gray
from tensorflow.keras.models import load_model, Model

from .RadiomicFeaturesExtractor import RadiomicFeaturesExtractor
from circa.processing.preprocessing import get_preprocessed_segmented_image
from circa.processing.ImageProcessorFactory import ImageProcessorFactory
from circa.config import SEGMENTED_IMAGE_NETWORK_IMG_SIZE, FEATURES_NN_MODEL
tf.get_logger().setLevel('ERROR')


class RadiomicFeaturesExtractorFactory:
    """Factory for radiomic features calculations."""

    def __init__(self, cache: Dict = None, mode=None):
        self.mode = mode
        self._radiomic_features_extractor = RadiomicFeaturesExtractor()
        if mode == 'nn':
            if cache is None:
                self.build_model()
            else:
                self.model = cache.get("features_nn_model", self.build_model())
        else:  # mode => 'lung' or 'lung_stripes'
            self.model = None

    def predict(self, image, mask, lung_stripes=False, mode=None):
        """
        Get radiomic features.

        Parameters
        ----------
        image : np.array
                array of shape 512x512 with normalization and without contrast enhancement.
        mask : np.array
                array, indicating region of an interest.
        lung_stripes : bool
                decision whether to calculate radiomic features based on 3 lung segments or lungs, is used of mode=None,
        mode : str
                decision whether to calculate radiomic features based on 3 lung segments, lungs or NN based.

        Returns
        ----------
        radiomic_feature : pd.DataFrame
                radiomic features.
        """
        if mode is not None:
            self.mode = mode

        if self.mode == 'lung_stripes':
            radiomic_features = self.get_lung_stripes_features(image, mask)
        elif self.mode == 'lung':
            radiomic_features = self.get_lung_features(image, mask)
        elif self.mode == 'nn':
            radiomic_features = self.get_nn_based_features(image, mask)
        else:
            # mode is None or other -
            if lung_stripes:
                radiomic_features = self.get_lung_stripes_features(image, mask)
            else:
                radiomic_features = self.get_lung_features(image, mask)
        return radiomic_features

    def get_lung_stripes_features(self, image, mask):
        """Get lung stripes/segments features."""
        radiomic_features = []
        mask_segments = self.cut_lung(mask)
        for single_segment, segment_name in zip(mask_segments, ['UL', 'ML', 'LL']):
            list_dict_features = self._radiomic_features_extractor.extract_radiomic_features(image, single_segment)
            list_dict_features = self.add_appendix_to_the_features(list_dict_features, segment_name)
            radiomic_features.extend(list_dict_features)
        df_radiomic_features = self.radiomic_features2df(radiomic_features)
        return df_radiomic_features

    def get_nn_based_features(self, image, mask):
        """Get nn based features."""
        def preprocess(image, mask=None, shape=None):
            """SegmentedImageClassifier preprocessing scheme"""
            self.image_processor_segmentation = ImageProcessorFactory(True)
            if mask is not None:
                image, _ = (
                    self.image_processor_segmentation.process_for_classification(
                        image.copy(), mask, enhance=False, negative=False
                    )
                )
            else:
                image = get_preprocessed_segmented_image(image.copy())

            if len(image.shape) == 3 and image.shape[2] == 3:
                image = rgb2gray(image)

            return image

        # model_input_shape = (self.model.layers[0].input.shape[1], self.model.layers[0].input.shape[2])
        # handle container preparation for one or more images
        if type(image) is list:
            image_preprocessed = np.zeros((len(image), *SEGMENTED_IMAGE_NETWORK_IMG_SIZE, 1), dtype=np.float32)
        elif type(image) is np.ndarray:
            if len(image.shape) > 2:
                image_preprocessed = np.zeros((image.shape[0], *SEGMENTED_IMAGE_NETWORK_IMG_SIZE, 1), dtype=np.float32)
                image_preprocessed = np.expand_dims(image_preprocessed, axis=-1)
            else:  # by default, input image should be 2D array
                image_preprocessed = np.zeros((1, *SEGMENTED_IMAGE_NETWORK_IMG_SIZE, 1), dtype=np.float32)
        else:
            # not list and not array... then what is that? Hehe that is problem to solve for future me.
            image_preprocessed = np.zeros((1, *SEGMENTED_IMAGE_NETWORK_IMG_SIZE, 1), dtype=np.float32)

        # preprocess
        for i in range(image_preprocessed.shape[0]):
            _image_preprocessed = preprocess(image, mask, shape=SEGMENTED_IMAGE_NETWORK_IMG_SIZE)
            image_preprocessed[i, ..., 0] = np.array(_image_preprocessed, np.float32)

        # predict features
        features = self.model.predict(image_preprocessed)
        df_features = pd.DataFrame(data=features, columns=[str(i) for i in range(features.shape[-1])],
                                   index=[j for j in range(image_preprocessed.shape[0])])
        return df_features

    def get_lung_features(self, image, mask):
        """Get lungs features."""
        radiomic_features = self._radiomic_features_extractor.extract_radiomic_features(image, mask)
        df_radiomic_features = self.radiomic_features2df(radiomic_features, sort_by_col=True)
        return df_radiomic_features

    def build_model(self):
        model = load_model(FEATURES_NN_MODEL, compile=False)
        features_nn_model = Model(inputs=model.input,
                                  outputs=model.get_layer("dense").output)
        self.model = features_nn_model

    @staticmethod
    def radiomic_features2df(list_dict_features, sort_by_col=False):
        """
        Convert list of features stored in dictionaries to np.array.

        Parameters
        ----------
        list_dict_features : list of dicts
                list containing dictionaries with radiomic features.
        sort_by_col : bool
                decision whether or not sort columns by names.

        Returns
        ----------
        temp_df : pd.DataFrame
                radiomic features.
        """
        temp_df = pd.DataFrame()
        for f in list_dict_features:
            for key, value in f.items():
                temp_df.loc[0, key] = value
        if sort_by_col:
            temp_df.sort_index(axis=1, inplace=True)  # for strange reason in the lungs_features.csv columns were sorted
        return temp_df

    @staticmethod
    def add_appendix_to_the_features(list_dict_features, appendix):
        """
        Add the appendix to the names of the radiomic features returned by the extractor.

        Parameters
        ----------
        list_dict_features : list of dicts
                list containing dictionaries with radiomic features.
        appendix : str
                name defining the lung segment.

        Returns
        ----------
        resulting_list_dict_features : list of dicts
                list of dictionaries with modified keys to fit the lung segment name.
        """
        resulting_list_dict_features = []
        for dict_features in list_dict_features:
            resulting_dict_features = dict_features.copy()
            for key, item in dict_features.items():
                resulting_dict_features[key + '_' + appendix] = resulting_dict_features.pop(key)
            resulting_list_dict_features.append(resulting_dict_features)
        return resulting_list_dict_features

    @staticmethod
    def cut_lung(mask):
        """
        Cut lung mask into 3 segments/stripes.

        Parameters
        ----------
        mask : np.array
                binary mask with values 0 and 1.

        Returns
        ----------
        resulting_list_dict_features : list np.arrays
                list of 3 lung segments/stripes.
        """
        mask = np.where(mask > 0, 1, 0)
        label_mask = measure.label(mask)
        props = measure.regionprops(label_mask)
        if len(props) == 0:
            return None
        props = props[0]
        min_row, min_col, max_row, max_col = props.bbox
        split = (max_row-min_row)//3
        lung_segments = []
        begin = min_row
        end = min_row + split
        for i in range(3):
            temp = np.zeros_like(mask)
            temp[begin:end, ...] = mask[begin:end, ...]
            begin = begin+split
            end = end + split
            if end > max_row:
                end = max_row
            lung_segments.append(temp)
        return lung_segments
