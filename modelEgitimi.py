import zipfile
import os

zip_dosyasi = "archive.zip"

with zipfile.ZipFile(zip_dosyasi, 'r') as zip_ref:
    zip_ref.extractall("fer2013_csv")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

ferData = pd.read_csv("/content/fer2013_csv/fer2013.csv")

trainImages = []
trainLabels = []
testImages = []
testLabels = []

for index, row in ferData.iterrows():
    pixels = np.array(row['pixels'].split(' '), dtype='float32')

    image = pixels.reshape(48, 48, 1)

    image = image / 255.0

    if row['Usage'] == 'Training':
        trainImages.append(image)
        trainLabels.append(row['emotion'])
    else:
        testImages.append(image)
        testLabels.append(row['emotion'])

trainImages = np.array(trainImages)
trainLabels = np.array(trainLabels)
testImages = np.array(testImages)
testLabels = np.array(testLabels)

print("Eğitim verisi boyutu:", trainImages.shape)
print("Test verisi boyutu:", testImages.shape)

plt.imshow(trainImages[0].reshape(48, 48), cmap='gray')
plt.title(f"Duygu Sınıfı (Etiket): {trainLabels[0]}")
plt.axis('off')
plt.show()

from tensorflow.keras import models, layers

model = models.Sequential()

# 1. EVRİŞİM BLOĞU
model.add(layers.Conv2D(64, (3, 3), padding='same', activation='relu', input_shape=(48, 48, 1)))
model.add(layers.BatchNormalization())
model.add(layers.Conv2D(64, (3, 3), padding='same', activation='relu'))
model.add(layers.BatchNormalization())
model.add(layers.MaxPooling2D(pool_size=(2, 2)))
model.add(layers.Dropout(0.25))

# 2. EVRİŞİM BLOĞU
model.add(layers.Conv2D(128, (3, 3), padding='same', activation='relu'))
model.add(layers.BatchNormalization())
model.add(layers.Conv2D(128, (3, 3), padding='same', activation='relu'))
model.add(layers.BatchNormalization())
model.add(layers.MaxPooling2D(pool_size=(2, 2)))
model.add(layers.Dropout(0.25))

# 3. EVRİŞİM BLOĞU
model.add(layers.Conv2D(256, (3, 3), padding='same', activation='relu'))
model.add(layers.BatchNormalization())
model.add(layers.Conv2D(256, (3, 3), padding='same', activation='relu'))
model.add(layers.BatchNormalization())
model.add(layers.MaxPooling2D(pool_size=(2, 2)))
model.add(layers.Dropout(0.25))

model.add(layers.Flatten())

model.add(layers.Dense(256, activation='relu'))
model.add(layers.BatchNormalization())
model.add(layers.Dropout(0.5))

model.add(layers.Dense(7, activation='softmax'))

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

from tensorflow.keras.callbacks import EarlyStopping

earlyStop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

epochs = 30

history = model.fit(
    trainImages, trainLabels,
    epochs=epochs,
    batch_size=64,
    validation_data=(testImages, testLabels),
    callbacks=[earlyStop]
)


model.save("fer2013_model.h5")

import matplotlib.pyplot as plt

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(1, len(acc) + 1)

plt.figure(figsize=(14, 5))

# Doğruluk Grafiği
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Eğitim Doğruluğu', marker='o')
plt.plot(epochs_range, val_acc, label='Test Doğruluğu', marker='o')
plt.legend(loc='lower right')
plt.title('Eğitim ve Test Doğruluğu')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

# Hata Grafiği
plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Eğitim Hatası', marker='o')
plt.plot(epochs_range, val_loss, label='Test Hatası', marker='o')
plt.legend(loc='upper right')
plt.title('Eğitim ve Test Hatası')
plt.xlabel('Epochs')
plt.ylabel('Loss')

plt.tight_layout()
plt.show()