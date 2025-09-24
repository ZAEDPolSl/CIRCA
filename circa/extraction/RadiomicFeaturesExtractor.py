import numpy as np
import SimpleITK as sitk
# pip install pyradiomics
from radiomics.firstorder import RadiomicsFirstOrder
from radiomics.glcm import RadiomicsGLCM
from radiomics.glszm import RadiomicsGLSZM
from radiomics.glrlm import RadiomicsGLRLM
from radiomics.ngtdm import RadiomicsNGTDM
from radiomics.gldm import RadiomicsGLDM

import logging
logger = logging.getLogger("radiomics.glcm")
logger.setLevel(logging.ERROR)


class RadiomicFeaturesExtractor:
    """
    Extract radiomic features from the image based on ROI.

    Note
    ----
    The model were trained on the features extracted with binwidth=0.01.

    Attributes
    ----------
    binwidth : float or int
            Width of the histogram bin considered during radiomic features calculations
    """

    def __init__(self, binwidth=0.1):
        self.binwidth = binwidth

    def extract_radiomic_features(self, image, mask=None):
        """
        Extract radiomic features.

        Parameters
        ----------
        image : np.array
                array of shape 512x512 with normalization and without contrast enhancement.
        mask : np.array
                array, indicating region of an interest.

        Returns
        ----------
        list_dict_features : list of dicts
                list containing dictionaries with radiomic features with their names as keys.
        """
        mask = self.handle_mask(image, mask)
        image = sitk.GetImageFromArray(image)
        mask = sitk.GetImageFromArray(mask)
        # get features
        first_order = RadiomicsFirstOrder(image, mask, binWidth=self.binwidth)
        glcm_features = RadiomicsGLCM(image, mask, binWidth=self.binwidth)
        glszm_features = RadiomicsGLSZM(image, mask, binWidth=self.binwidth)
        glrlm_features = RadiomicsGLRLM(image, mask, binWidth=self.binwidth)
        ngtdm_features = RadiomicsNGTDM(image, mask, binWidth=self.binwidth)
        gldm_features = RadiomicsGLDM(image, mask, binWidth=self.binwidth)
        fof = first_order.execute()
        glcmf = glcm_features.execute()
        glszmf = glszm_features.execute()
        glrlmf = glrlm_features.execute()
        ngtdmf = ngtdm_features.execute()
        gldmf = gldm_features.execute()
        return [fof, glcmf, glszmf, glrlmf, ngtdmf, gldmf]

    @staticmethod
    def handle_mask(image, mask):
        """
        If mask is None consider whole image as ROI, binaries mask.

        Parameters
        ----------
        image : np.array
                array of shape 512x512 with normalization and without contrast enhancement.
        mask : np.array
                array, indicating region of an interest.

        Returns
        -------
        mask : np.array
                array, indicating region of an interest without issues.

        """
        if mask is None:
            mask = np.ones_like(image)
        mask[mask > 1] = 1
        mask[mask < 1] = 0
        return mask
