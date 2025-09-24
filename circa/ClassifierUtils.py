from skimage.color import rgb2gray
from PIL import Image
import cv2
import tensorflow as tf
from deepctr.layers import custom_objects
from tensorflow.keras import backend
from tensorflow.keras.layers import Flatten
from skimage.morphology import convex_hull_image
from scipy.ndimage import gaussian_gradient_magnitude, morphology
from skimage.morphology import closing, opening, selem
from skimage import transform, measure, io, img_as_float
from scipy.ndimage.morphology import binary_fill_holes
from scipy import stats
from collections import OrderedDict
import skimage.morphology as morph
from scipy.stats import multivariate_normal as mvn


import os
import pydicom
import numpy as np
from .file_type_checker import is_image
import io
from math import e
# import imquality.brisque as brisque

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


def fisher_results_aggregation(p_mdl1, p_mdl2):
    """Aggregation of results from two models with Fisher method.

    Args:
        p_mdl1 (np.array): vector of probabilities from model 1
        p_mdl2 (np.array): vector of probabilities from model 2

    Returns:
        p_out (np.array): vector of probabilities after integration
    """
    N = len(p_mdl1)
    p_out = np.zeros((N, 1))
    for a in range(N):
        X2 = -2 * (np.log(1 - p_mdl1[a]) + np.log(1 - p_mdl2[a]))
        p_out[a] = stats.chi2.cdf(X2, 2)
    p_out = p_out / np.sum(p_out)
    return p_out


def check_segmentation_quality(image):
    """Calculates quality score for lung segmentation.

    Args:
        image (np.ndarray): image processed for classification

    Returns:
        out (logical): True if the segmentation is bad
        score (float): quality score
    """
    mask = separate_lungs(image)
    labeled_mask = measure.label(mask)
    props = measure.regionprops(labeled_mask)
    if len(props) < 2:
        score = 0
        return True, score
    else:
        # four measurements for lung shape
        m1 = np.min([prop.eccentricity for prop in props])
        m2 = np.mean([prop.orientation for prop in props])
        m3 = np.min([prop.area for prop in props]) / (
            image.shape[0] * image.shape[1]
        )
        m4 = np.min([prop.solidity for prop in props])

        # scale measurements if needed
        m2 = 1 - np.abs(m2) / 90

        # create lung segmentation score as a mean of all measurements
        score = np.mean([m1, m2, m3, m4])

        # find low score outliers using threshold from Huberta method
        thr = 0.7259
        out = score <= thr
        return out, score
    
def low_resolution_image(image):
    """Checks if image has too low resolution for the analysis."""
    if (image.shape[0]<=300) | (image.shape[1]<=300):
        return True
    else:
        return False
    
    
def image_quality_model_pred(img, x_shape, x_shape_bbox, y_shape, y_shape_bbox):
    """Image quality assessment before superresolution using bisque and bbox shape.
    If False, the image can be corrected with superresolution, True otherwise."""
    if ((x_shape <= 300) | (y_shape <= 300)):
        low_qual = True
    else:
        # Parameters:
        thres = 0.584
        coeffs = np.array([30.76179500, -0.09211931, -0.12371165, 0.05012361, 342.63288927]) 
        # regression coefficients: x_shape_bbox, y_shape_bbox, brisque, Resolution_MPx_bbox

        # Features
        resolution = x_shape_bbox * y_shape_bbox / 1000000
        # bri = brisque.score(img)
        bri = 0

        feature_vals = np.array([1, x_shape_bbox, y_shape_bbox, bri, resolution])  
        # values of features in the model

        # Probabilities
        L = sum(coeffs * feature_vals)
        p = (e ** L) / (1 + (e ** L))  # predicted probability

        low_qual = p > thres  # is quality low?

    return low_qual

def bbox_quality_check(stats):
    """Calculates bbox quality. If False, the image should be
    analysed only with the whole network (without superresolution
    and hull paths)"""
    mask_ratio = stats[1]/(stats[0][0]*stats[0][1]) * 100
    if mask_ratio > 29.5888:
        return True
    else:
        return False

def separate_lungs(image):
    """Separates lungs after processing with align_lungs"""
    mask = np.where(image > 0, 1, 0)

    mask = morphology.binary_erosion(mask, np.ones((5, 5)))
    mask = morphology.binary_fill_holes(mask)

    labeled_mask = measure.label(mask)
    props = measure.regionprops(labeled_mask)
    if len(props) < 2:
        tmp = np.sum(mask, axis=0)
        tmp[0 : np.round(0.4 * mask.shape[1]).astype("int")] = 1000
        tmp[np.round(0.6 * mask.shape[1]).astype("int") :] = 1000
        min_val = np.min(tmp)
        min_ind = list(np.where(tmp == min_val))[0][0]
        if min_val > 0:
            mask[:, min_ind] = 0
    return np.where(mask, 1, 0)


def read_dicom_image(dicom_img_path):
    """Loads dicom data."""
    dicom_data = pydicom.dcmread(dicom_img_path, force=True)
    dicom_array = dicom_data.pixel_array
    if is_negative(dicom_data):
        dicom_array = dicom_array.max() - dicom_array
    return dicom_array


def minmax(img):
    return (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-10)


def is_negative(dicom_file):
    """Checks if the dicom image is negative."""
    if 0x20500020 in dicom_file and dicom_file[0x20500020].value == "INVERSE":
        return True
    elif (
        0x00280004 in dicom_file
        and dicom_file[0x00280004].value == "MONOCHROME1"
    ):
        return True
    else:
        return False


def get_temp_image_size(image, dest_size=1024):
    """Checks the input image size to determine the appropriate
    size during processing.
    """
    n, m = image.shape
    if n > dest_size or m > dest_size:
        return dest_size
    else:
        return np.max([n, m])


def get_ordered_labels(label_mask):
    """Determines the lung labels in labeled mask from left to right."""
    temp_vec = np.reshape(
        label_mask, (label_mask.shape[0] * label_mask.shape[1], 1), order="F"
    )
    temp_list = list(temp_vec[temp_vec > 0])
    labels = list(OrderedDict.fromkeys(temp_list))
    return labels


def resize_to_square(image):
    """Resizes and padds numpy array to destination size maintaining the
    aspect ratio.
    """
    x_temp, y_temp = image.shape
    if x_temp != y_temp:
        if x_temp < y_temp:
            target_size = y_temp
            border_size = np.round((target_size - x_temp) / 2).astype("int")
            new_image = np.zeros((target_size, target_size))
            new_image[border_size : border_size + x_temp, :] = image
        else:
            target_size = x_temp
            border_size = np.round((target_size - y_temp) / 2).astype("int")
            new_image = np.zeros((target_size, target_size))
            new_image[:, border_size : border_size + y_temp] = image
    else:
        new_image = image
    return new_image


def label_lungs(mask):
    """Takes two largest objects in the mask and label them."""
    mask = np.where(mask > 0, 1, 0)
    mask = morphology.binary_fill_holes(
        mask, structure=np.ones((5, 5))
    ).astype(int)
    label_mask = measure.label(mask)
    props = measure.regionprops(label_mask)
    areas = [props[x].area for x in range(len(props))]
    M = sorted(range(len(areas)), key=lambda k: areas[k], reverse=True)
    M = [i + 1 for i in M]
    new_label_mask = label_mask * 0
    if len(M) >= 2:
        new_label_mask[label_mask == M[0]] = 1
        new_label_mask[label_mask == M[1]] = 2
    return mask, new_label_mask


def align_lungs(dicom_norm, label_mask):
    """Lungs alignment procedure."""
    lung_labels = get_ordered_labels(label_mask)

    m1 = np.zeros(label_mask.shape)
    m2 = np.zeros(label_mask.shape)

    m1[label_mask == lung_labels[0]] = 1
    m2[label_mask == lung_labels[1]] = 1

    cut_m1, _ = cut_image_to_bbox(m1, dicom_norm)
    cut_m2, _ = cut_image_to_bbox(m2, dicom_norm)
    x1, y1 = cut_m1.shape
    x2, y2 = cut_m2.shape

    limited = np.zeros((np.max([x1, x2]), y1 + y2))

    limited[0:x1, 0:y1] = cut_m1
    limited[0:x2, y1 : y1 + y2] = cut_m2
    return limited


def add_margin_to_bbox(image, bbox, perc=0.05):
    """Adds margin of specified percent of pixels to the bounding box."""
    n, m = image.squeeze().shape
    bbox_n = bbox[2] - bbox[0]
    bbox_m = bbox[3] - bbox[1]
    x_mar = bbox_n * perc
    y_mar = bbox_m * perc
    new_b0 = np.round(np.max([0, bbox[0] - x_mar])).astype("int")
    new_b1 = np.round(np.max([0, bbox[1] - y_mar])).astype("int")
    new_b2 = np.round(np.min([n, bbox[2] + x_mar])).astype("int")
    new_b3 = np.round(np.min([m, bbox[3] + y_mar])).astype("int")
    return new_b0, new_b1, new_b2, new_b3


def convert_data_to_numpy(input_data):
    if not is_image(io.BytesIO(input_data)):
        image = read_dicom_image(io.BytesIO(input_data))
    else:
        image = Image.open(io.BytesIO(input_data))
        image = np.array(image)
        image = np.array(image)
    if len(image.shape) == 3 and image.shape[2]:
        image = rgb2gray(image)
    return image


def cut_image_to_bbox(binary, dicom_norm, margin=None):
    """Cuts image to the edges of an object in binary mask."""
    props = measure.regionprops(binary.astype('int'))
    bbox = props[0].bbox
    if margin is not None:
        b0, b1, b2, b3 = add_margin_to_bbox(dicom_norm, bbox, perc=margin)
    else:
        b0, b1, b2, b3 = bbox
    cut_image = dicom_norm[b0:b2, b1:b3]
    cut_mask = binary[b0:b2, b1:b3]
    return cut_image, cut_mask


def CE_e(img, radius=6, stop_condition=20):
    """
    Contrast Enhancement of Medical X-Ray ImageUsing Morphological
    Operators with OptimalStructuring Element, https://arxiv.org/pdf/1905.08545.pdf
    :param img: 2D np array, image
    :param radius: int [1-N], radius of the structuring element used for morphology operations
    :param stop_condition: int, value to which Edge content (EC) difference is compared,
                           if EC difference is smaller
    then 'stop_condition' current value of radius consider to be optimal
                          (recommended: 10-100 depending on the problem)
    :return: 2D np array, Contrast enhanced image normalized in between values [0-1]
    """
    A = minmax(img)
    ECA = np.sum(gaussian_gradient_magnitude(A, 1))
    prevEC = 0
    # radius adapt to the image
    if radius is None:
        convMtx = [np.Inf]
        for r in range(1, 15):
            # define SE as B
            B = selem.disk(r)
            # opening and closing operations defined in the paper
            Atop = A - opening(A, selem=B)
            Abot = closing(A, selem=B) - A
            Aenhanced = A + Atop - Abot
            Aenhanced = np.clip(Aenhanced, a_min=0, a_max=1)
            # Edge content calculations
            EC = np.sum(gaussian_gradient_magnitude(Aenhanced, 1))
            # min max scaling processed image
            # Aenhanced_normed = (Aenhanced - np.min(Aenhanced))/(np.max(Aenhanced)-np.min(Aenhanced))
            # stopping condition
            conv = EC - prevEC
            convMtx.append(conv)
            if convMtx[-2] - convMtx[-1] < stop_condition:
                break
            prevEC = EC
    # pre-defined radius
    else:
        B = selem.disk(radius)
        Atop = A - opening(A, selem=B)
        Abot = closing(A, selem=B) - A
        Aenhanced = A + Atop - Abot
        Aenhanced = np.clip(Aenhanced, a_min=0, a_max=1)

        EC = np.sum(gaussian_gradient_magnitude(Aenhanced, 1))

        # Aenhanced_normed = (Aenhanced - np.min(Aenhanced)) / (np.max(Aenhanced) - np.min(Aenhanced))
    return Aenhanced


def convex_hull(image, set_constant=1):
    """
    Convex hull, create set of pixels included into the smallest convex polygon that surround all white pixels in the
    input.
    Args:
        image: [np.array] binary mask image (object of interest has to be white)
        set_constant: [int] value with which the mask is going to be filled
    Returns:
        {np.array} resulting polygons representing lungs included in the input image
    """
    if np.sum(image) > 0:
        mask, new_label_mask = label_lungs(image)
        # if label lungs failed because there is only one lung
        if len(np.unique(new_label_mask)) < 2:
            image_chull = convex_hull_image(mask)
        # if there are two lungs
        else:
            # get left and tight half
            lung1 = np.zeros(image.shape)
            lung2 = np.zeros(image.shape)
            lung1[new_label_mask == 1] = 1
            lung2[new_label_mask == 2] = 1
            # convex hull
            chull_lung1 = convex_hull_image(lung1)
            chull_lung2 = convex_hull_image(lung2)
            # form final image
            image_chull = chull_lung1 + chull_lung2
        image_chull[image_chull > 0] = set_constant
        return image_chull
    return image


def fix_dims(image):
    if len(image.shape) == 2:
        image = np.expand_dims(image, axis=0)
        image = np.expand_dims(image, axis=-1)
    return image


def segment(image, model):
    # image = resize_pad_image(image)
    image_original = image.copy()
    image = preprocess(image)
    mask = model.predict(image)
    mask, reg = postprocess(mask)
    image_segmented = extract_lungs(image_original, mask[0, :, :, 0])  #
    return image_segmented, mask, reg


def preprocess(image):
    image = standardize(image)
    image = fix_dims(image)
    return image


def postprocess(mask):
    mask = mask.astype("uint8")
    mask[0, :, :, 0], reg = retain_big_objects(
        mask[0, :, :, 0], return_regions=True
    )
    mask[0, :, :, 0] = smoothen(mask[0, :, :, 0])
    mask[0, :, :, 0] = binarize(mask[0, :, :, 0])
    return mask, reg


def extract_lungs(image, mask, save_path=None):
    new_image = image * mask
    if save_path is not None:
        cv2.imwrite(save_path, new_image)
    return new_image


def dice_coef(y_true, y_pred):
    flatten_layer = Flatten()
    y_true_f = flatten_layer(y_true)
    y_pred_f = flatten_layer(y_pred)
    intersection = backend.sum(y_true_f * y_pred_f)
    return (2.0 * intersection + 1) / (
        backend.sum(y_true_f) + backend.sum(y_pred_f) + 1
    )


def dice_coef_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)


def standardize(X, mean=0.5802127, st_deviation=0.288578):
    X = (X - mean) / st_deviation
    return X


def resize_pad_image(im, dest_size=512, mask=False):
    old_size = im.size

    ratio = float(dest_size) / max(old_size)
    new_size = tuple([int(x * ratio) for x in old_size])

    im = im.resize(new_size, Image.ANTIALIAS)

    new_im = Image.new("RGB", (dest_size, dest_size))
    new_im.paste(
        im, ((dest_size - new_size[0]) // 2, (dest_size - new_size[1]) // 2)
    )

    new_im = new_im.convert("L")

    if mask:
        new_im = new_im.point(lambda x: 0 if x < 128 else 255, "1")

    return np.array(new_im)


def binarize(Ypred):
    Ypred[Ypred > 0.5] = 1
    Ypred[Ypred < 0.5] = 0
    return Ypred


def retain_big_objects(mask, number=2, return_regions=False):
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


def smoothen(image):
    im_arr_morph = image.copy()
    im_arr_morph = morph.area_opening(im_arr_morph)
    im_arr_morph = morph.area_closing(im_arr_morph)
    # im_hull = morph.convex_hull_object(im_arr_morph)
    im_arr_morph = binary_fill_holes(im_arr_morph)
    return im_arr_morph


def load_model(model_path):
    custom_objects["dice_coef"] = dice_coef
    custom_objects["dice_coef_loss"] = dice_coef_loss
    model = tf.keras.models.load_model(
        model_path, custom_objects=custom_objects
    )
    return model


def calculate_shape_stats(reg):
    major_axis = np.array([x.major_axis_length for x in reg])
    perim = np.array([x.perimeter for x in reg])
    area = np.array([x.area for x in reg])
    C1 = np.mean(perim) / np.pi
    C2 = 2 * np.sqrt(np.mean(area) / np.pi)
    Lp2 = np.mean(major_axis) / np.mean(perim)
    if np.isnan(Lp2) or np.isnan(C2):
        Lp2 = 0
        C2 = 0
    return C1, C2, Lp2


def score_lungs(masks):
    reg = measure.label(masks)
    reg = measure.regionprops(reg)
    C1 = []
    C2 = []
    Lp2 = []
    if len(reg) > 0:
        C1, C2, Lp2 = calculate_shape_stats(reg)
    else:
        C1, C2, Lp2 = 0, 0, 0
    return C1, C2, Lp2


def check_input_image(segm, scaler, svm):
    # svm = pickle.load(open('DL\\SVM_model_07052020.pkl', 'rb'))
    # scaler = pickle.load(open('DL\\SVM_scaler_07052020.pkl', 'rb'))
    C1, C2, Lp2 = score_lungs(segm)
    X = np.transpose([C1, C2, Lp2])
    X = np.expand_dims(X, axis=0)
    X_scaled = scaler.transform(X)
    y_pred = svm.predict(X_scaled)
    return np.where(y_pred == 1, True, False)


def up_dims(image):
    if len(image.shape) == 2:
        image = np.expand_dims(image, axis=-1)
        image = np.expand_dims(image, axis=0)
    elif len(image.shape) == 3:
        image = np.expand_dims(image, axis=0)
    return image


def overlay_mask(image, mask):
    """Overlay contour on the image."""
    orig_shape = image.shape
    if type(image) != np.uint8:
        image = np.array(image * 255, np.uint8)
    if image.shape[-1] != 3 and len(image.shape) != 3:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if len(mask.shape) > 2:
        mask = mask[0, :, :, 0]
    if image.shape != mask.shape:
        # mask = transform.resize(mask, (1024, 1024))
        mask = transform.resize(np.array(mask, dtype=np.float32), (image.shape[0], image.shape[1]))
    if np.max(mask) != 255:
        mask = mask * 255
    # mask overlay
    mask = np.array(mask, np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # find countour
    contours = sorted(contours, key=len)
    for idx in range(2):
        lw = np.max([1, (orig_shape[0] * 2) / 512])
        image = cv2.drawContours(image, contours, idx, (91, 129, 181), int(lw), lineType=8)  # draw contour on original image
    # hull overlay
    mask_hull = convex_hull(mask)
    mask_hull = np.array(mask_hull, np.uint8)
    contours_hull, hierarchy = cv2.findContours(mask_hull, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # find countour
    contours_hull = sorted(contours_hull, key=len)
    for idx in range(2):
        lw = (orig_shape[0] * 3) / 512
        image = cv2.drawContours(image, contours_hull, idx, (34, 80, 128), int(lw))  # draw contour on original image

    return image


def assign_sub_type(umap_prediction: np.ndarray, group: str):
    """
    Assigns sub-class based on umap embedding and main class.

    Parameters
    ----------
    umap_prediction : np.array
            umap coordinates
    group : str
            main class of the image (normal, pneumonia or covid)

    Returns
    -------
    c_name : str
            sub-class name

    Examples
    -------
    u1, u2 = embedding
    u1 = 5
    u2 = 5
    group = 'covid'
    """
    gmm_cov = {}
    umap_prediction = umap_prediction.flatten()
    u1, u2 = umap_prediction[0], umap_prediction[1]
    if group == "covid":
        gmm_alpha = np.array([0.6614, 0.0757, 0.2629])
        gmm_mean = np.array([[14.4055, 14.0122], [10.9870, 8.8992], [21.5491, 11.8070]])
        gmm_cov = np.array([[[13.0822, -3.8969], [-3.8969, 14.5393]],
                            [[41.5440, -18.1854], [-18.1854, 36.3958]],
                            [[2.8052, -3.0276], [-3.0276, 12.7402]]])
    elif group == "normal":
        gmm_alpha = np.array([0.2700, 0.4477, 0.2823])
        gmm_mean = np.array([[-1.7414, -3.9914], [2.1595, 13.7157], [-8.2966, 5.9571]])
        gmm_cov = np.array([[[15.6147, 4.0265], [4.0265, 19.7434]],
                            [[23.5947, -2.7454], [-2.7454, 25.9910]],
                            [[6.5711, 4.0688], [4.0688, 40.8621]]])
    elif group == "pneumonia":
        gmm_alpha = np.array([0.1469, 0.6244, 0.2287])
        gmm_mean = np.array([[19.0556, -2.8105], [11.6449, 1.5217], [9.5816, -8.1774]])
        gmm_cov = np.array([[[5.8045, 5.5683], [5.5683, 19.0970]],
                            [[29.4434, 1.5592], [1.5592, 30.0202]],
                            [[13.0330, -1.4949], [-1.4949, 7.7499]]])

    n_comp = gmm_alpha.size

    # calculate association of patient to GMM model components
    probs = np.zeros(n_comp)
    for a in range(n_comp):
        probs[a] = gmm_alpha[a] * mvn.pdf(np.array([u1, u2]), mean=gmm_mean[a,], cov=gmm_cov[a,])

    # find the component with the highest probability
    k = np.argmax(probs)
    c_name = group[0] + str(k + 1) + " X" + str(round(gmm_mean[k, 0])) + " Y" + str(round(gmm_mean[k, 1]))

    # modify the name using lookup table
    c_name = c_name[:2]

    if c_name == "c1": c_name = "C2"
    if c_name == "c2": c_name = "C3"
    if c_name == "c3": c_name = "C1"
    if c_name == "n1": c_name = "N2"
    if c_name == "n2": c_name = "N3"
    if c_name == "n3": c_name = "N1"
    if c_name == "p1": c_name = "P2"
    if c_name == "p2": c_name = "P3"
    if c_name == "p3": c_name = "P1"
    return c_name
