import os
import numpy as np
from tqdm import tqdm
from pathlib import Path
from skimage.io import imread
from circa.main import analyzer


if __name__ == "__main__":
    f = open('sample.jpg', "rb")
    input_image = f.read()
    f.close()
    output = analyzer.input_analysis(input_image)
    print(output["diag"])
