import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# ✅ apna trained model load karo
model = tf.keras.models.load_model('veg_freshness_model.h5')

# ✅ class labels (same order me jaisa folders me tha)
class_labels = ['ripe', 'unripe', 'old', 'damaged']

# ✅ image ka path likho jise test karna hai
img_path = 'test_image.jpg'  # <-- yahan apni image ka naam likhna

# ✅ image load aur preprocess karna
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# ✅ prediction
pred = model.predict(img_array)
predicted_class = class_labels[np.argmax(pred)]

print("✅ Prediction:", predicted_class)
#test_image.jpg