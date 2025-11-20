import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# ------------------------------------------
# 1) DATA AUGMENTATION (important)
# ------------------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    brightness_range=[0.5, 1.5],
    zoom_range=0.3,
    horizontal_flip=True,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_dir = 'dataset/ieee-mbl-cls/train'
val_dir = 'dataset/ieee-mbl-cls/val'

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(128,128),
    batch_size=32,
    class_mode='categorical'
)

val_data = val_datagen.flow_from_directory(
    val_dir,
    target_size=(128,128),
    batch_size=32,
    class_mode='categorical'
)

# ------------------------------------------
# 2) CLASS WEIGHT — to fix bias
# ------------------------------------------
classes = np.unique(train_data.classes)

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=train_data.classes
)

class_weights = dict(enumerate(class_weights))
print("CLASS WEIGHTS: ", class_weights)

# ------------------------------------------
# 3) BETTER MODEL — MobileNetV2
# ------------------------------------------
base = tf.keras.applications.MobileNetV2(
    input_shape=(128,128,3),
    include_top=False,
    weights='imagenet'
)
base.trainable = False

model = tf.keras.Sequential([
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(train_data.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# ------------------------------------------
# 4) TRAIN MODEL
# ------------------------------------------
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    class_weight=class_weights
)

# ------------------------------------------
# 5) SAVE MODEL
# ------------------------------------------
model.save("veg_freshness_model.h5")
print("✔ Model Trained & Saved as veg_freshness_model.h5")
