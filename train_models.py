import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

IMG_SIZE = (96, 96)
NUM_AGE_CLASSES = 10
AGE_BINS = [0,10,20,30,40,50,60,70,80,90,120]

def load_utkface(dataset_path):
    images, ages, genders = [], [], []
    for img_name in os.listdir(dataset_path):
        if not (img_name.endswith('.jpg') or img_name.endswith('.png') or img_name.endswith('.jpeg')):
            continue
        try:
            age, gender, _ = img_name.split("_")[:3]
            age = int(age)
            gender = int(gender)  # 0=male, 1=female
            img = cv2.imread(os.path.join(dataset_path, img_name))
            img = cv2.resize(img, IMG_SIZE)
            img = img.astype(np.float32) / 255.0
            images.append(img)
            ages.append(age)
            genders.append(gender)
        except Exception:
            continue
    return np.array(images), np.array(ages), np.array(genders)

def build_gender_model(input_shape):
    m = Sequential()
    m.add(Conv2D(64, (3,3), activation='relu', padding='same', input_shape=input_shape))
    m.add(BatchNormalization())
    m.add(Conv2D(64, (3,3), activation='relu', padding='same'))
    m.add(BatchNormalization())
    m.add(MaxPooling2D((2,2)))
    m.add(Dropout(0.25))

    m.add(Conv2D(128, (3,3), activation='relu', padding='same'))
    m.add(BatchNormalization())
    m.add(Conv2D(128, (3,3), activation='relu', padding='same'))
    m.add(BatchNormalization())
    m.add(MaxPooling2D((2,2)))
    m.add(Dropout(0.25))

    m.add(Flatten())
    m.add(Dense(512, activation='relu'))
    m.add(BatchNormalization())
    m.add(Dropout(0.5))
    m.add(Dense(1, activation='sigmoid'))
    m.compile(optimizer=Adam(1e-3), loss='binary_crossentropy', metrics=['accuracy'])
    return m

def build_age_model(input_shape, num_classes=NUM_AGE_CLASSES):
    m = Sequential()
    m.add(Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape))
    m.add(BatchNormalization())
    m.add(MaxPooling2D((2,2)))
    m.add(Dropout(0.25))

    m.add(Conv2D(64, (3,3), activation='relu', padding='same'))
    m.add(BatchNormalization())
    m.add(MaxPooling2D((2,2)))
    m.add(Dropout(0.25))

    m.add(Conv2D(128, (3,3), activation='relu', padding='same'))
    m.add(BatchNormalization())
    m.add(MaxPooling2D((2,2)))
    m.add(Dropout(0.25))

    m.add(Flatten())
    m.add(Dense(512, activation='relu'))
    m.add(BatchNormalization())
    m.add(Dropout(0.5))
    m.add(Dense(num_classes, activation='softmax'))
    m.compile(optimizer=Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
    return m

if __name__ == "__main__":
    dataset_path = "UTKFace"  # change if needed
    print(f"Loading dataset from {dataset_path} ...")
    X, ages, genders = load_utkface(dataset_path)
    print(f"Loaded: images={X.shape}, ages={ages.shape}, genders={genders.shape}")

    # Age binning
    age_classes = np.digitize(ages, bins=AGE_BINS) - 1
    y_age_cat = to_categorical(age_classes, num_classes=NUM_AGE_CLASSES)

    X_train, X_test, y_age_train, y_age_test, y_gender_train, y_gender_test = train_test_split(
        X, y_age_cat, genders, test_size=0.2, random_state=42
    )

    input_shape = (IMG_SIZE[0], IMG_SIZE[1], 3)

    # Train gender
    gender_model = build_gender_model(input_shape)
    h_gender = gender_model.fit(X_train, y_gender_train, validation_data=(X_test, y_gender_test),
                                epochs=10, batch_size=32)

    # Train age
    age_model = build_age_model(input_shape, NUM_AGE_CLASSES)
    h_age = age_model.fit(X_train, y_age_train, validation_data=(X_test, y_age_test),
                          epochs=10, batch_size=32)

    os.makedirs("models", exist_ok=True)
    gender_model.save("models/gender_model.h5")
    age_model.save("models/age_model.h5")
    print("Saved models to ./models/")

    # Optional: quick plots
    try:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(h_gender.history['accuracy']); plt.plot(h_gender.history['val_accuracy'])
        plt.title('Gender Accuracy'); plt.xlabel('epoch'); plt.ylabel('acc'); plt.legend(['train','val'])
        plt.savefig('gender_acc.png', dpi=150)

        plt.figure()
        plt.plot(h_age.history['accuracy']); plt.plot(h_age.history['val_accuracy'])
        plt.title('Age Accuracy'); plt.xlabel('epoch'); plt.ylabel('acc'); plt.legend(['train','val'])
        plt.savefig('age_acc.png', dpi=150)
    except Exception:
        pass
