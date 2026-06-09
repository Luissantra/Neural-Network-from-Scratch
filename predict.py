import cv2
import numpy as np

# Importar la clase Model del paquete nn
from nn import Model

if __name__ == '__main__':
    # Label index to label name relation
    fashion_mnist_labels = {
        0: 'T-shirt/top',
        1: 'Trouser',
        2: 'Pullover',
        3: 'Dress',
        4: 'Coat',
        5: 'Sandal',
        6: 'Shirt',
        7: 'Sneaker',
        8: 'Bag',
        9: 'Ankle boot'
    }

    # Read an image
    image_data = cv2.imread('samples/sneaker.png', cv2.IMREAD_GRAYSCALE)

    # Resize to the same size as Fashion MNIST images
    image_data = cv2.resize(image_data, (28, 28))

    # Invert image colors (Comentado porque la imagen ya es del dataset original con fondo negro)
    # image_data = 255 - image_data

    # Reshape and scale pixel data
    image_data = (image_data.reshape(1, -1).astype(np.float32) / 127.5) - 1

    # Load the model
    model = Model.load('models/fashion_mnist_small.model')
    
    # Print the model summary
    model.summary()

    # Predict on the image
    confidences = model.predict(image_data)

    # Get prediction instead of confidence levels
    predictions = model.output_layer_activation.predictions(confidences)

    # Get label name from label index
    prediction = fashion_mnist_labels[predictions[0]]

    print(f"Prediction: {prediction}")

    # Draw the interactive neural network visualization
    from utils.visualize import draw_neural_network
    print("Drawing neural network visualization...")
    draw_neural_network(model, image_data, fashion_mnist_labels)