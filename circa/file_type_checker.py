from enum import Enum
import pydicom
import imghdr


class FILETYPE(Enum):
    IMAGE = 1
    DICOM = 2


image_encodings = ['png', 'jpeg', 'jpg', 'tiff', 'bmp']


def is_dicom(file_path):

    dcm = pydicom.dcmread(file_path, force=True)

    test = isinstance(dcm, 'FileDataset')

    try:
        arr = type(dcm)
    except:
        return False
    return True


def is_image(file_path):
    image_type = imghdr.what(file_path)
    if image_type in image_encodings:
        return True
    else:
        return False


def check_file_type(file_path):

    if is_dicom(file_path):
        return FILETYPE.DICOM
    elif is_image(file_path):
        return FILETYPE.IMAGE
    else:
        return None
