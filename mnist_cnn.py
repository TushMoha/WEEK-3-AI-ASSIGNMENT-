# mnist_cnn.py
# Deep Learning CNN on MNIST Handwritten Digits using TensorFlow
# Saves 5 sample predictions as images instead of displaying them

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# 1️⃣ Load dataset (TensorFlow will download automatically)
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2️⃣ Normalize pixel values (0-255 → 0-1 range)
x_train = x_train / 255.0
x_test = x_test / 255.0

# 3️⃣ Reshape to include channel dimension (for CNN input)
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# 4️⃣ Build CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(10, activation='softmax')
])

# 5️⃣ Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 6️⃣ Train the model
print("Training the model...")
history = model.fit(x_train, y_train, epochs=5, validation_split=0.1)

# 7️⃣ Evaluate the model
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"\n✅ Test accuracy: {test_acc * 100:.2f}%")

# 8️⃣ Visualize and SAVE 5 random predictions as image files
print("\nSaving 5 sample prediction images...")
predictions = model.predict(x_test)

for i in range(5):
    index = np.random.randint(0, len(x_test))
    plt.imshow(x_test[index].reshape(28,28), cmap='gray')
    plt.title(f"Predicted: {np.argmax(predictions[index])}, Actual: {y_test[index]}")
    filename = f"prediction_{i+1}.png"
    plt.savefig(filename)
    plt.close()
    print(f"✅ Saved {filename}")

print("\nAll sample predictions saved successfully!")
