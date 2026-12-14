import os
os.chdir(r'C:\Users\Tno\OneDrive\Lipnet_nchu\LipNet')

import tensorflow as tf
from tensorflow.keras.models import load_model

def CTCLoss(y_true, y_pred):
    bl = tf.cast(tf.shape(y_true)[0], dtype="int64")
    il = tf.cast(tf.shape(y_pred)[1], dtype="int64") * tf.ones((bl, 1), dtype="int64")
    ll = tf.cast(tf.shape(y_true)[1], dtype="int64") * tf.ones((bl, 1), dtype="int64")
    return tf.keras.backend.ctc_batch_cost(y_true, y_pred, il, ll)

MODEL_PATH = 'models/trained_model_grid_multi_width05_yolov8.h5'
model = load_model(MODEL_PATH, custom_objects={'CTCLoss': CTCLoss}, compile=False)

concrete_func = tf.function(lambda x: model(x)).get_concrete_function(
    tf.TensorSpec([1, 75, 46, 140, 1], model.inputs[0].dtype, name='input'))

out_dir = 'models/width05_yolov8_savedmodel_onnx'
tf.saved_model.save(model, out_dir, signatures={'serving_default': concrete_func})

print(f'[成功] SavedModel 已存到: {out_dir}')
