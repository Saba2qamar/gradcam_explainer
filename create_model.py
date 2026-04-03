from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Flatten, Dense

model = Sequential([
    Conv2D(16, (3,3), activation='relu', input_shape=(224,224,3)),
    Flatten(),
    Dense(1, activation='sigmoid')
])

model.save("deepfake_model.h5")

print(" Model created successfully")