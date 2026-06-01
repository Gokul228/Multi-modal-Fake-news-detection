import numpy as np
import matplotlib.pyplot as plt
import os
import seaborn as sns
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing import image
from tensorflow.keras import models, layers
from tensorflow.keras.applications import Xception
from tensorflow.keras.applications.xception import preprocess_input

print("Importing libraries completed.")

train_folder = "Data/"

# 🔥 Xception requires 299x299
img_width = 299
img_height = 299

batch_size = 16
epochs = 10

# Load class names
train_class_names = os.listdir(train_folder)
print("Classes:", train_class_names)

x = []
y = []

# Load images
for folder in os.listdir(train_folder):
    image_list = os.listdir(train_folder + "/" + folder)
    for img_name in image_list:
        img = image.load_img(train_folder + "/" + folder + "/" + img_name,
                             target_size=(img_width, img_height))

        img = image.img_to_array(img)
        img = preprocess_input(img)

        x.append(img)
        y.append(train_class_names.index(folder))

print("Dataset Loaded.")

x = np.array(x)
y = to_categorical(y)

print("X shape:", x.shape)
print("Y shape:", y.shape)

# ===========================
# 🔥 Xception Model
# ===========================

input_layer = layers.Input(shape=(img_width, img_height, 3))

base_model = Xception(weights='imagenet',
                      include_top=False,
                      input_tensor=input_layer)

# Freeze base layers
for layer in base_model.layers:
    layer.trainable = False

# Custom top layers
x_layer = base_model.output
x_layer = layers.GlobalAveragePooling2D()(x_layer)
x_layer = layers.BatchNormalization()(x_layer)
x_layer = layers.Dense(256, activation='relu')(x_layer)
x_layer = layers.Dropout(0.5)(x_layer)

output_layer = layers.Dense(len(train_class_names), activation='softmax')(x_layer)

model = models.Model(inputs=input_layer, outputs=output_layer)

model.summary()

# ===========================
# Train Test Split
# ===========================

from sklearn.model_selection import train_test_split

xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.2, random_state=0)

# Compile
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train
history = model.fit(xtrain, ytrain,
                    epochs=epochs,
                    batch_size=batch_size,
                    validation_data=(xtest, ytest),
                    verbose=1)

# Save model
model.save("xception.h5")

print("Model training completed.")

# ===========================
# Accuracy Plot
# ===========================

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
epochs_range = range(len(acc))

plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend()
plt.title('Accuracy')
plt.show()

# ===========================
# Loss Plot
# ===========================

loss_train = history.history['loss']
loss_val = history.history['val_loss']

plt.plot(epochs_range, loss_train, label='Training Loss')
plt.plot(epochs_range, loss_val, label='Validation Loss')
plt.legend()
plt.title('Loss')
plt.show()

# ===========================
# Evaluation
# ===========================

y_pred = model.predict(xtest)
y_pred = np.argmax(y_pred, axis=1)
y_true = np.argmax(ytest, axis=1)

from sklearn.metrics import classification_report, confusion_matrix

print(classification_report(y_true, y_pred))

cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Xception")
plt.show()
