from re import S
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from coray.config import (
    SR_HIGH_RESOLUTION,
    SR_LOW_RESOLUTION,
    SUPERRESOLUTION_SOURCE_DATA_PATH,
    SUPERRESOLUTION_THRESHOLD,
    SUPERRESOLUTION_DATA_PATH,
    SR_HIGH_RES_IMAGES_PATH,
    SR_LOW_RES_IMAGES_PATH,
    SHAPE_INFO_CSV_PATH,
    NULL_STRING,
    SUPERRESOLUTION_CSV_PATH,
    SR_TRAINING_DATA_PATH,
)
import os
import shutil
import fire

from skimage.io import imread, imsave
from skimage.transform import resize
from skimage.color import gray2rgb
from skimage.color import rgba2rgb

import logging
import sys

logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
logging.getLogger("PIL").setLevel(logging.WARNING)

from tqdm import tqdm
import PIL.Image
from PIL import Image

np.random.seed(1)


def init_superresolution_dataframe():
    filenames = os.listdir(SUPERRESOLUTION_SOURCE_DATA_PATH)

    full_paths = [
        os.path.join(SUPERRESOLUTION_SOURCE_DATA_PATH, filename)
        for filename in filenames
    ]

    logging.info("Reading images dimensions...")
    df_data = []
    for full_path, filename in tqdm(zip(full_paths, filenames)):
        img = imread(full_path)
        x_shape, y_shape = img.shape[0], img.shape[1]
        row = [filename, full_path, x_shape, y_shape]
        df_data.append(row)

    df = pd.DataFrame(
        data=df_data, columns=["filename", "full_path", "x_shape", "y_shape"]
    )

    df["x_shape"] = df["x_shape"].astype(int)
    df["y_shape"] = df["y_shape"].astype(int)

    df["total_number_of_pixels"] = df["x_shape"] * df["y_shape"]
    df["sr_type"] = NULL_STRING

    # Assign categories to each image
    df.loc[
        df["total_number_of_pixels"] < SUPERRESOLUTION_THRESHOLD, "sr_type"
    ] = "LOW_RES"

    df.loc[
        df["total_number_of_pixels"] >= SUPERRESOLUTION_THRESHOLD, "sr_type"
    ] = "HIGH_RES"

    return df


def copy_files(filenames, src_path, dest_path):
    for filename in filenames:

        print("Copying file..")

        file_source_path = os.path.join(src_path, filename)

        print(file_source_path)

        if os.path.exists(file_source_path):

            print("Path exists")

            file_dest_path = os.path.join(dest_path, filename)

            shutil.copy(file_source_path, file_dest_path)


def prepare_dataset_for_sr(init=False):

    if init:
        df = init_superresolution_dataframe()
    else:
        df = pd.read_csv(SUPERRESOLUTION_CSV_PATH)

    os.makedirs(SR_LOW_RES_IMAGES_PATH, exist_ok=True)
    os.makedirs(SR_HIGH_RES_IMAGES_PATH, exist_ok=True)

    # df = df.loc[df["class"] == "covid"]

    low_res_filenames = df.loc[df["sr_type"] == "LOW_RES", "filename"].values
    high_res_filenames = df.loc[df["sr_type"] == "HIGH_RES", "filename"].values

    copy_files(
        low_res_filenames,
        SUPERRESOLUTION_SOURCE_DATA_PATH,
        SR_LOW_RES_IMAGES_PATH,
    )
    copy_files(
        high_res_filenames,
        SUPERRESOLUTION_SOURCE_DATA_PATH,
        SR_HIGH_RES_IMAGES_PATH,
    )

    logging.info(f"Saving metadata csv file to {SUPERRESOLUTION_CSV_PATH}")
    df.to_csv(SUPERRESOLUTION_CSV_PATH, index=False)


def init_training_directory_structure():
    os.makedirs(SR_TRAINING_DATA_PATH, exist_ok=True)

    os.makedirs(os.path.join(SR_TRAINING_DATA_PATH, "train"), exist_ok=True)
    os.makedirs(os.path.join(SR_TRAINING_DATA_PATH, "val"), exist_ok=True)

    os.makedirs(
        os.path.join(SR_TRAINING_DATA_PATH, "train", "x"), exist_ok=True
    )
    os.makedirs(
        os.path.join(SR_TRAINING_DATA_PATH, "train", "y"), exist_ok=True
    )

    os.makedirs(os.path.join(SR_TRAINING_DATA_PATH, "val", "x"), exist_ok=True)
    os.makedirs(os.path.join(SR_TRAINING_DATA_PATH, "val", "y"), exist_ok=True)


def create_superresolution_dataset(
    df, output_path, src_data_path=SR_HIGH_RES_IMAGES_PATH
):

    filenames = df["filename"].values
    filepaths = [
        os.path.join(src_data_path, filename) for filename in filenames
    ]

    for filepath, filename in zip(filepaths, filenames):
        try:
            img = imread(filepath)
            if img.shape[-1] == 4:
                img = rgba2rgb(img)
            img_high_res = resize(img, SR_HIGH_RESOLUTION)

            img_low_res = img_high_res.copy()
            img_low_res = resize(img_low_res, SR_LOW_RESOLUTION)

            imsave(os.path.join(output_path, "x", filename), img_low_res)
            imsave(os.path.join(output_path, "y", filename), img_high_res)
        except:
            continue


def create_train_val_sets():

    df = pd.read_csv(SUPERRESOLUTION_CSV_PATH)

    df_hr = df.loc[df["sr_type"] == "HIGH_RES"]

    df_hr = df_hr.sample(frac=1.0)

    NO_OBS = df_hr.shape[0]

    TRAIN_SET_SIZE = int(0.7 * NO_OBS)

    df_train = df_hr.iloc[:TRAIN_SET_SIZE, :]

    df_val = df_hr.iloc[TRAIN_SET_SIZE:, :]

    df_train["ds_type"] = "TRAIN"
    df_val["ds_type"] = "VAL"

    init_training_directory_structure()

    # create_superresolution_dataset(
    #     df_train, os.path.join(SR_TRAINING_DATA_PATH, "train")
    # )

    create_superresolution_dataset(
        df_val, os.path.join(SR_TRAINING_DATA_PATH, "val")
    )

    df = pd.concat([df_train, df_val])

    df.to_csv(SUPERRESOLUTION_CSV_PATH, index=False)


def convert_to_png(input_path, output_path):

    os.makedirs(output_path, exist_ok=True)

    filenames = os.listdir(input_path)
    file_paths = [os.path.join(input_path, filename) for filename in filenames]

    for filename, file_path in zip(filenames, file_paths):

        try:

            img = imread(file_path)

            img = img - img.min()
            img = img / img.max()
            img *= 255
            if img.shape[-1] == 4:
                rgba_image = PIL.Image.open(file_path)
                img = np.asarray(rgba_image.convert("RGB"))

            if img.shape[-1] != 3:
                img = gray2rgb(img)
            img = img.astype(np.uint8)

            new_filename = filename[:-5]
            # new_filename = new_filename.replace(".", "_")
            new_filename = new_filename + ".png"

            imsave(os.path.join(output_path, new_filename), img)
        except:
            continue


def augment_dataset(input_y_path, out_path_x, out_path_y):

    compression_levels = [20, 40, 60, 80]

    os.makedirs(out_path_x, exist_ok=True)
    os.makedirs(out_path_y, exist_ok=True)

    for filename in tqdm(os.listdir(input_y_path)):

        for c_level in compression_levels:

            img = Image.open(os.path.join(input_y_path, filename))

            new_filename = filename[:-4] + f"_{c_level}.jpg"
            img.save(os.path.join(out_path_y, new_filename), quality=100)

            img = img.resize((256, 256))
            img.save(os.path.join(out_path_x, new_filename), quality=c_level)

    for filename in tqdm(os.listdir(input_y_path)):

        for c_level in compression_levels:

            img = Image.open(os.path.join(input_y_path, filename))

            new_filename = filename[:-4] + f"_{c_level}_128.jpg"
            img.save(os.path.join(out_path_y, new_filename), quality=100)

            img = img.resize((128, 128))
            img = img.resize((256, 256))
            img.save(os.path.join(out_path_x, new_filename), quality=c_level)


def convert_data_to_png():
    # convert_to_png(
    #     r"D:\Circa\Dane Superresolution\raw\data\train\x",
    #     r"D:\Circa\Dane Superresolution\raw\data\train\x_jpg",
    # )

    # convert_to_png(
    #     r"D:\Circa\Dane Superresolution\raw\data\train\y",
    #     r"D:\Circa\Dane Superresolution\raw\data\train\y_jpg",
    # )

    # convert_to_png(
    #     r"D:\Circa\Dane Superresolution\raw\data\val\x",
    #     r"D:\Circa\Dane Superresolution\raw\data\val\x_jpg",
    # )

    # convert_to_png(
    #     r"D:\Circa\Dane Superresolution\raw\data\val\y",
    #     r"D:\Circa\Dane Superresolution\raw\data\val\y_jpg",
    # )

    convert_to_png(
        r"E:\bboxes\tiff_bbox",
        r"E:\bboxes\bbox_png",
    )


def fix_colors(lr_path, hr_path, output_path):
    filenames = os.listdir(hr_path)

    for filename in filenames:

        img_lr = imread(os.path.join(lr_path, filename))
        img_hr = imread(os.path.join(hr_path, filename))
        img_hr = img_hr.astype(np.float)

        for i in range(img_lr.shape[-1]):

            mean_lr, std_lr = np.mean(img_lr[..., i]), np.std(img_lr[..., i])
            mean_hr, std_hr = np.mean(img_hr[..., i]), np.std(img_hr[..., i])

            mean_diff = mean_lr - mean_hr
            std_coeff = std_hr / std_lr

            img_hr[..., i] = img_hr[..., i] + mean_diff
            # img_hr[..., i] = img_hr[..., i] * std_coeff

        img_hr[img_hr > 255] = 255
        img_hr[img_hr < 0] = 0
        img_hr = img_hr.astype(np.uint8)

        imsave(os.path.join(output_path, filename), img_hr)


def copy_low_res_photos(src_dir, ref_dir, target_dir):

    os.makedirs(target_dir, exist_ok=True)

    filenames = os.listdir(ref_dir)

    for filename in filenames:

        shutil.copy(
            os.path.join(src_dir, filename), os.path.join(target_dir, filename)
        )


def find_low_res_photos(src_dir, output_dir, dim_size=512):
    os.makedirs(output_dir, exist_ok=True)

    filenames = os.listdir(src_dir)

    for filename in tqdm(filenames):

        img = imread(os.path.join(src_dir, filename))

        if img.shape[0] < 512 or img.shape[1] < 512:
            shutil.copy(
                os.path.join(src_dir, filename),
                os.path.join(output_dir, filename),
            )


import imquality.brisque as brisque


def calculate_brisque_score(
    input_dir=r"D:\Circa\Dane Superresolution\cropped\out_test\test_jpg\rrdn-C4-D3-G64-G064-T10-x2\2021-10-02_1621",
):
    filenames = os.listdir(input_dir)

    data = []

    for filename in tqdm(filenames):

        path = os.path.join(input_dir, filename)
        img = imread(path)
        img = Image.fromarray(img)
        score = brisque.score(img)

        data.append([filename, score])

    df = pd.DataFrame(data=data, columns=["filename", "brisque_score"])

    df.to_csv(r"C:\Users\wprazuch\Desktop\temp\out3.csv", index=False)


def run_pipeline(init=False):
    # prepare_dataset_for_sr(init=init)
    # create_train_val_sets()

    convert_data_to_png()


if __name__ == "__main__":
    fire.Fire()

    # fix_colors(
    #     r"D:\Circa\Dane Superresolution\data\val\x_jpg",
    #     r"D:\Circa\Dane Superresolution\data\val\predictions3\x_jpg\rdn-C4-D3-G64-G064-T10-x2\2021-08-17_0804",
    #     r"D:\Circa\Dane Superresolution\data\val\predictions3\x_jpg\rdn-C4-D3-G64-G064-T10-x2\2021-08-17_0804_corrected",
    # )
