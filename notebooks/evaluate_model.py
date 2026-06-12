import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

model_path = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\models\best_model.h5"
data_dir = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\data\augmented"
results_dir = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\results"

# Load model
print("Loading model...")
model = tf.keras.models.load_model(model_path)

# Load test data
from tensorflow.keras.preprocessing.image import ImageDataGenerator

test_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

test_generator = test_datagen.flow_from_directory(
    data_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

class_names = list(test_generator.class_indices.keys())
print(f"Classes: {class_names}")

# Predict
print("\nRunning predictions...")
predictions = model.predict(test_generator, verbose=1)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_generator.classes

# Classification Report
print("\n=== Classification Report ===")
print(classification_report(true_classes, predicted_classes, target_names=class_names))

# Confusion Matrix
cm = confusion_matrix(true_classes, predicted_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig(os.path.join(results_dir, 'confusion_matrix.png'))
plt.show()
print("\n✅ Evaluation complete!")
print(f"✅ Confusion matrix saved!")