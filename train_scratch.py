import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

BASE_DIR  = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai"
DATA_DIR  = os.path.join(BASE_DIR, "data", "split")
MODEL_DIR = os.path.join(BASE_DIR, "models")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR   = os.path.join(DATA_DIR, "val")
TEST_DIR  = os.path.join(DATA_DIR, "test")

IMG_SIZE = 64
BATCH    = 32
EPOCHS   = 50

os.makedirs(MODEL_DIR, exist_ok=True)

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=180,
    horizontal_flip=True,
    vertical_flip=True,
    zoom_range=0.2,
    width_shift_range=0.15,
    height_shift_range=0.15,
    fill_mode='reflect'
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR, target_size=(IMG_SIZE,IMG_SIZE),
    batch_size=BATCH, class_mode='binary'
)
val_gen = val_datagen.flow_from_directory(
    VAL_DIR, target_size=(IMG_SIZE,IMG_SIZE),
    batch_size=BATCH, class_mode='binary'
)
test_gen = val_datagen.flow_from_directory(
    TEST_DIR, target_size=(IMG_SIZE,IMG_SIZE),
    batch_size=BATCH, class_mode='binary', shuffle=False
)

print(f"\n✅ Train:{train_gen.samples} Val:{val_gen.samples} Test:{test_gen.samples}")
print(f"✅ Classes: {train_gen.class_indices}\n")

# ── MODEL 1 — CNN + Autoencoder (Joshi 2022) ──
def build_model1():
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Conv2D(16, 3, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    encoded = layers.MaxPooling2D(2,2)(x)
    # Decoder
    x = layers.Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu')(encoded)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2DTranspose(16, 3, strides=2, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    # Classifier
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    return Model(inputs, outputs, name='Model1_CNN_Autoencoder')

# ── MODEL 2 — fc-CNN (Folmsbee 2018) ──
def build_model2():
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Conv2D(16, 3, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2,2)(x)
    # fc-CNN: Conv1x1 instead of Dense
    x = layers.Conv2D(32, 1, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    return Model(inputs, outputs, name='Model2_fcCNN')

# ── MODEL 3 — CNN + Inception (Joshi 2022) ──
def inception_block(x, filters):
    a = layers.Conv2D(filters, 1, padding='same', activation='relu')(x)
    b = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    c = layers.Conv2D(filters, 5, padding='same', activation='relu')(x)
    d = layers.MaxPooling2D(3, strides=1, padding='same')(x)
    d = layers.Conv2D(filters, 1, padding='same', activation='relu')(d)
    return layers.Concatenate()([a, b, c, d])

def build_model3():
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Conv2D(16, 3, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = inception_block(x, 8)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = inception_block(x, 16)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    return Model(inputs, outputs, name='Model3_CNN_Inception')

# ── MODEL 4 — MC Dropout CNN (Gal 2016) ──
class MCDropout(tf.keras.layers.Dropout):
    def call(self, inputs):
        return super().call(inputs, training=True)

def build_model4():
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Conv2D(16, 3, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = MCDropout(0.2)(x)
    x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = MCDropout(0.2)(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = MCDropout(0.4)(x)
    x = layers.Dense(32, activation='relu')(x)
    x = MCDropout(0.4)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    return Model(inputs, outputs, name='Model4_MCDropout')

def train_model(model, save_name):
    print(f"\n{'='*50}\n  Training: {model.name}\n{'='*50}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    save_path = os.path.join(MODEL_DIR, f"{save_name}.h5")
    callbacks = [
        ModelCheckpoint(save_path, save_best_only=True, monitor='val_accuracy', verbose=1),
        EarlyStopping(patience=10, restore_best_weights=True, monitor='val_accuracy', verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6, verbose=1)
    ]
    model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, callbacks=callbacks, verbose=1)
    test_gen.reset()
    loss, acc = model.evaluate(test_gen, verbose=0)
    print(f"\n✅ {model.name} — Test Accuracy: {acc*100:.2f}%")
    return acc

print("\n🚀 Training 4 scratch models — no pretrained weights\n")
results = {}
results['CNN+Autoencoder (Joshi 2022)'] = train_model(build_model1(), 'model1_autoencoder')
results['fc-CNN (Folmsbee 2018)']       = train_model(build_model2(), 'model2_fccnn')
results['CNN+Inception (Joshi 2022)']   = train_model(build_model3(), 'model3_inception')
results['MC Dropout CNN (Gal 2016)']    = train_model(build_model4(), 'model4_mcdropout')

print("\n" + "="*50)
print("  FINAL RESULTS SUMMARY")
print("="*50)
for name, acc in results.items():
    print(f"  {name:42s}: {acc*100:.2f}%")
print(f"\n  Ensemble Expected: {np.mean(list(results.values()))*100:.2f}%")
print("="*50)
print("\n✅ All 4 models saved — now run: python app.py")