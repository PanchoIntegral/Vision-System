# test_install.py
import tensorflow as tf
import cv2
import numpy as np

print(f"TensorFlow version: {tf.__version__}")
print(f"OpenCV version: {cv2.__version__}")
print(f"NumPy version: {np.__version__}")
print(f"GPU disponible: {tf.config.list_physical_devices('GPU')}")