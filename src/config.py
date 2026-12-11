import os
import random
import numpy as np
import tensorflow as tf

SEED = 42
IMG_SIZE = 224
BATCH = 32

CLASSES = ["CBB", "CBSD", "CGM", "CMD", "Saine"]

DATA_DIR = "data/raw"
SPLITS_PATH = "data/splits.csv"
KB_PATH = "kb/traitements.json"
MODEL_BEST_PATH = "models/best.keras"

def set_seed(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)