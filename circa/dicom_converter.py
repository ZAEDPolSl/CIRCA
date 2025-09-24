import pydicom
import numpy as np
from flask import request
from flask_restful import Resource
import base64
import io
import traceback
import sys
from PIL import Image
import matplotlib
import string
import random
import os
from .file_type_checker import is_image

matplotlib.use('Agg')
from matplotlib import pyplot as plt

import gdcm
import pylibjpeg

from .ClassifierUtils import convert_data_to_numpy
 

class DicomConvert(Resource):

    def image_histogram_equalization(self, image, number_bins=256):
        # from http://www.janeriksolem.net/2009/06/histogram-equalization-with-python-and.html
        # get image histogram
        image_histogram, bins = np.histogram(image.flatten(), number_bins, density=True)
        cdf = image_histogram.cumsum()  # cumulative distribution function
        cdf = 255 * cdf / cdf[-1]  # normalize
        # use linear interpolation of cdf to find new pixel values
        image_equalized = np.interp(image.flatten(), bins[:-1], cdf)
        return image_equalized.reshape(image.shape), cdf

    def is_negative(self, dicom_file):
        if 0x20500020 in dicom_file and dicom_file[0x20500020].value == 'INVERSE':
            return True
        elif 0x00280004 in dicom_file and dicom_file[0x00280004].value == 'MONOCHROME1':
            return True
        else:
            return False

    def __init__(self, **kwargs):
        self.cache = kwargs

    def randomString(self, stringLength=10):
        letters = string.ascii_lowercase
        return ''.join(random.choice(letters) for i in range(stringLength))

    def init_cache(self, cache):
        self.cache = cache

    def cleanup(self, files_to_remove):

        for f in files_to_remove:
            try:
                os.remove(f)
            except OSError as e:
                print("Error: %s : %s" % (f, e.strerror))

    def analyze(self, input_dicom):
        try:
            input_buf = io.BytesIO(input_dicom)

            dataset = pydicom.dcmread(input_buf, force=True)

            size = dataset.pixel_array.shape
            print(size)

            #pix_arr = dataset.pixel_array

            pix_arr = convert_data_to_numpy(input_dicom)
            
            if self.is_negative(dataset):
                pix_arr = pix_arr.max() - pix_arr

            img_array, cdf = self.image_histogram_equalization(pix_arr)

            with io.BytesIO() as output:
                with Image.fromarray(img_array) as img:
                    img = img.convert("L")
                    img.save(output, 'PNG')
                buf = output.getvalue()

            plt.imshow(dataset.pixel_array, interpolation='nearest', cmap=plt.cm.bone)
            plt.axis('off')

            buf_org = io.BytesIO()
            plt.savefig(buf_org, format='png', bbox_inches='tight')
            buf_org.seek(0)

            plt.close()

            img_output = base64.b64encode(buf).decode('utf-8')
            img_org = base64.b64encode(buf_org.read()).decode('utf-8')

            dataOuput = {
                'valid': 'OK',
                'height': size[0],
                'width': size[1],
                'image': img_output,
                'image_org': img_org
            }

            return dataOuput

        except:
            dataOuput = {'valid': 'FAIL',
                         'error': 'Server exception:\n' \
                                  + ''.join(traceback.format_exception(*sys.exc_info()))}
            print(dataOuput['error'])

            return dataOuput

    def parse_input_stream(self, input_data):
        return base64.b64decode(input_data.json['data'])

    def post(self):

        input_dicom = self.parse_input_stream(request)

        if not is_image(io.BytesIO(input_dicom)):

            return self.analyze(input_dicom)

        else:

            dataOuput = {'valid': 'FAIL',
                         'error': 'this is not dicom'}

            return dataOuput
