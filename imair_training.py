import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input
from tensorflow.keras.utils import to_categorical
from pyts.image import GramianAngularField

# 1. Configuration
DATASET_PATH = "Cleaned_Synced_Dataset.csv"

MAX_TIMESTEPS = 100
IMG_SIZE = 100  # Same as MAX_TIMESTEPS for GADF


def load_data():
    print(f"Loading data from {DATASET_PATH}...")
    df = pd.read_csv(DATASET_PATH)

    # Using complete dataset

    sequences = []
    labels = []

    grouped = df.groupby('Source_File')
    for filename, group in grouped:
        data = group[['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']].values
        label = group['Label'].iloc[0]

        if len(data) >= MAX_TIMESTEPS:
            data = data[:MAX_TIMESTEPS]
        else:
            padding = np.zeros((MAX_TIMESTEPS - len(data), 6))
            data = np.vstack((data, padding))

        sequences.append(data)
        labels.append(label)

    X = np.array(sequences)
    y_raw = np.array(labels)

    print(f"Loaded {len(X)} samples for complete dataset.")
    return X, y_raw


def generate_gadf_images(X_data):
    """
    Transforms (N, 100, 3) arrays into (N, 100, 100, 3) GADF images.
    """
    N, T, F = X_data.shape
    assert F == 3, "Expected 3 channels (X, Y, Z)"

    gadf = GramianAngularField(method='difference', image_size=T)

    images = np.zeros((N, T, T, 3), dtype=np.float32)
    for c in range(3):
        # pyts expects 2D array (n_samples, n_timestamps)
        channel_data = X_data[:, :, c]
        # Transform and store in the respective RGB channel
        images[:, :, :, c] = gadf.fit_transform(channel_data)

    return images


def build_densenet_model(input_shape, num_classes, model_name):
    """
    Builds a DenseNet model for Image Classification using pre-trained weights.
    We use DenseNet121 instead of 161 for faster training and reasonable memory usage.
    """
    base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=input_shape)

    # Unfreeze base model layers for full accuracy
    for layer in base_model.layers:
        layer.trainable = True

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions, name=model_name)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def main():
    X, y_raw = load_data()

    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw)
    y_cat = to_categorical(y_encoded)
    num_classes = len(le.classes_)

    print(f"Classes found: {list(le.classes_)}")

    # Extract Accelerometer and Gyroscope separately
    X_acc = X[:, :, 0:3]  # Columns 0,1,2
    X_gyro = X[:, :, 3:6]  # Columns 3,4,5

    print("Generating GADF Images for Accelerometer...")
    X_acc_img = generate_gadf_images(X_acc)

    print("Generating GADF Images for Gyroscope...")
    X_gyro_img = generate_gadf_images(X_gyro)

    # Split the dataset
    # We must split indices to ensure correspondence between Accel and Gyro images
    indices = np.arange(len(X_acc_img))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42, stratify=y_encoded)

    X_acc_train, X_acc_test = X_acc_img[train_idx], X_acc_img[test_idx]
    X_gyro_train, X_gyro_test = X_gyro_img[train_idx], X_gyro_img[test_idx]
    y_train, y_test = y_cat[train_idx], y_cat[test_idx]

    input_shape = (IMG_SIZE, IMG_SIZE, 3)

    # Build models
    print("\n--- Training Accelerometer Model ---")
    model_acc = build_densenet_model(input_shape, num_classes, "DenseNet_Acc")

    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

    early_stop_acc = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    chkpt_acc = ModelCheckpoint("imair_accel_model.keras", monitor='val_accuracy', save_best_only=True)

    model_acc.fit(X_acc_train, y_train,
                  validation_data=(X_acc_test, y_test),
                  epochs=50, batch_size=32, verbose=1,
                  callbacks=[early_stop_acc, chkpt_acc])

    print("\n--- Training Gyroscope Model ---")
    model_gyro = build_densenet_model(input_shape, num_classes, "DenseNet_Gyro")

    early_stop_gyro = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    chkpt_gyro = ModelCheckpoint("imair_gyro_model.keras", monitor='val_accuracy', save_best_only=True)

    model_gyro.fit(X_gyro_train, y_train,
                   validation_data=(X_gyro_test, y_test),
                   epochs=50, batch_size=32, verbose=1,
                   callbacks=[early_stop_gyro, chkpt_gyro])

    # Evaluation and Probability Fusion
    print("\n--- Evaluating Models and Performing Fusion ---")

    pred_acc = model_acc.predict(X_acc_test)
    pred_gyro = model_gyro.predict(X_gyro_test)

    # Fusion is exactly as described in equation (1) of the paper
    pred_fusion = (pred_acc + pred_gyro) / 2.0

    # Evaluate Accuracy
    y_true_classes = np.argmax(y_test, axis=1)

    acc_only_accuracy = np.mean(np.argmax(pred_acc, axis=1) == y_true_classes)
    gyro_only_accuracy = np.mean(np.argmax(pred_gyro, axis=1) == y_true_classes)
    fusion_accuracy = np.mean(np.argmax(pred_fusion, axis=1) == y_true_classes)

    print(f"Accelerometer-only Accuracy : {acc_only_accuracy * 100:.2f}%")
    print(f"Gyroscope-only Accuracy     : {gyro_only_accuracy * 100:.2f}%")
    print(f"ImAiR FUSION ACCURACY       : {fusion_accuracy * 100:.2f}%")

    # Save the models
    model_acc.save("imair_accel_model.keras")
    model_gyro.save("imair_gyro_model.keras")
    import pickle
    with open("model_metadata.pkl", "wb") as f:
        pickle.dump({'label_encoder': le}, f)

    print("Saved dual models and metadata successfully.")


if __name__ == "__main__":
    main()
