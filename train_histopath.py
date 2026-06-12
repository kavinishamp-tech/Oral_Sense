import tensorflow as tf
from tensorflow.keras.applications import ResNet50, DenseNet121
from tensorflow.keras.applications.resnet50 import preprocess_input as res_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as dense_preprocess
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import os

DATA_DIR = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data\histopath"
SAVE_DIR = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\models"
IMG_SIZE = 224
BATCH    = 16
EPOCHS   = 50

def make_generators(preprocess_fn):
    train_gen = ImageDataGenerator(
        preprocessing_function=preprocess_fn,
        validation_split=0.2,
        rotation_range=180,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    ).flow_from_directory(
        DATA_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH,
        class_mode='binary',
        subset='training',
        shuffle=True
    )
    val_gen = ImageDataGenerator(
        preprocessing_function=preprocess_fn,
        validation_split=0.2
    ).flow_from_directory(
        DATA_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH,
        class_mode='binary',
        subset='validation',
        shuffle=False
    )
    return train_gen, val_gen

def build_model(base_fn, name, lr=1e-4):
    base = base_fn(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    # Unfreeze all layers for ResNet and DenseNet
    for layer in base.layers:
        layer.trainable = False
    for layer in base.layers[-50:]:
        layer.trainable = True

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    output = layers.Dense(1, activation='sigmoid')(x)

    model = Model(inputs=base.input, outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy',
                 tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )
    print(f"{name} parameters: {model.count_params():,}")
    return model

models_config = [
    (ResNet50,    'ResNet50',    'histopath_resnet50.h5',    res_preprocess,   1e-4),
    (DenseNet121, 'DenseNet121', 'histopath_densenet121.h5', dense_preprocess, 1e-4),
]

for base_fn, name, save_name, preprocess_fn, lr in models_config:
    print(f"\n{'='*50}")
    print(f"Training {name}...")
    print(f"{'='*50}")

    train_gen, val_gen = make_generators(preprocess_fn)

    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_gen.classes),
        y=train_gen.classes
    )
    class_weight_dict = dict(enumerate(class_weights))
    print("Class indices:", train_gen.class_indices)
    print("Class weights:", class_weight_dict)

    model = build_model(base_fn, name, lr)
    save_path = os.path.join(SAVE_DIR, save_name)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            save_path, monitor='val_auc',
            save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_auc', patience=10,
            restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=4, verbose=1
        )
    ]

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        class_weight=class_weight_dict,
        callbacks=callbacks
    )

    print(f"Saved {name} to {save_path}")

print("\nALL MODELS TRAINED!")
print("EfficientNetB4: histopath_efficientnetb4.h5")
print("ResNet50: histopath_resnet50.h5")
print("DenseNet121: histopath_densenet121.h5")