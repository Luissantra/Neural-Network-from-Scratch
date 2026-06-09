import argparse
import numpy as np
# pyrefly: ignore [missing-import]
import cv2
# pyrefly: ignore [missing-import]
import nnfs
import sys
import os

# Importar las clases de nuestro paquete nn
from nn import Model, Layer_Dense, Layer_Dropout, Activation_ReLU, Activation_Softmax, Loss_CategoricalCrossentropy, Optimizer_Adam, Accuracy_Categorical, create_data_mnist
from utils.visualize_training import TrainingCollector, compute_loss_landscape, render_training_video

def main():
    parser = argparse.ArgumentParser(description='Train Neural Network on Fashion MNIST.')
    parser.add_argument('--size', type=str, choices=['small', 'normal'], default='small',
                        help='Size of the model to train ("small" or "normal")')
    args = parser.parse_args()

    # Dictionary mapping label numbers to names for Fashion MNIST
    labels_dict = {
        0: 'T-shirt/top', 1: 'Trouser', 2: 'Pullover', 3: 'Dress', 4: 'Coat',
        5: 'Sandal', 6: 'Shirt', 7: 'Sneaker', 8: 'Bag', 9: 'Ankle boot'
    }

    nnfs.init()

    # Fijar semilla aleatoria para reproducibilidad
    np.random.seed(42)

    print("Cargando el dataset Fashion MNIST...")
    X, y, X_test, y_test = create_data_mnist('data')

    # Guardar una imagen de prueba (un pantalón, que es la etiqueta 1)
    if args.size == 'normal':
        print("Guardando 'samples/pants.png'...")
        for i in range(len(y_test)):
            if y_test[i] == 1:
                cv2.imwrite('samples/pants.png', X_test[i])
                break

    # Preprocesamiento de los datos para la red neuronal
    # Aplanamos las imágenes y las escalamos entre -1 y 1
    X = (X.reshape(X.shape[0], -1).astype(np.float32) - 127.5) / 127.5
    X_test = (X_test.reshape(X_test.shape[0], -1).astype(np.float32) - 127.5) / 127.5

    # ¡CRÍTICO! Mezclar los datos de entrenamiento aleatoriamente.
    # La función create_data_mnist lee las carpetas secuencialmente, por lo que las clases están agrupadas.
    keys = np.array(range(X.shape[0]))
    np.random.shuffle(keys)
    X = X[keys]
    y = y[keys]

    # Separar un conjunto de validación (10% de los datos) para evitar fugas de datos
    val_samples = int(len(X) * 0.1)
    X_val = X[:val_samples]
    y_val = y[:val_samples]
    X = X[val_samples:]
    y = y[val_samples:]

    print(f"Configurando el modelo ({args.size})...")
    model = Model()

    if args.size == 'small':
        n_neurons = 16
        epochs = 10
        optimizer = Optimizer_Adam(learning_rate=0.005, decay=5e-4)
        model_name = 'fashion_mnist_small.model'
        video_name = 'training_visualization.mp4'
    else:
        n_neurons = 128
        epochs = 20
        optimizer = Optimizer_Adam(decay=1e-3)
        model_name = 'fashion_mnist.model'
        video_name = 'training_visualization_normal.mp4'

    # Añadir capas
    model.add(Layer_Dense(X.shape[1], n_neurons, weight_regularizer_l2=5e-4, bias_regularizer_l2=5e-4))
    model.add(Activation_ReLU())
    model.add(Layer_Dropout(0.1))
    model.add(Layer_Dense(n_neurons, n_neurons, weight_regularizer_l2=5e-4, bias_regularizer_l2=5e-4))
    model.add(Activation_ReLU())
    model.add(Layer_Dropout(0.1))
    model.add(Layer_Dense(n_neurons, 10))
    model.add(Activation_Softmax())

    # Configurar el modelo con pérdida, optimizador y precisión
    model.set(
        loss=Loss_CategoricalCrossentropy(),
        optimizer=optimizer,
        accuracy=Accuracy_Categorical()
    )

    model.finalize()

    # Entrenar el modelo
    print(f"Entrenando el modelo {args.size} (puede tardar un momento)...")

    # Inicializamos el recolector para grabar frames de la animación
    collector = TrainingCollector(record_every=50)

    model.train(X, y, validation_data=(X_val, y_val), epochs=epochs, batch_size=128, print_every=100, callback=collector, epoch_callback=collector.on_epoch_end)

    print("\nEvaluando el modelo en el conjunto de prueba (Test Set)...")
    test_loss, test_acc = model.evaluate(X_test, y_test, batch_size=128)
    print(f"Resultados finales Test Set - Pérdida: {test_loss:.3f}, Precisión: {test_acc:.3f}\n")

    # Guardar el modelo entrenado
    print(f"Guardando el modelo entrenado en 'models/{model_name}'...")
    model.save(f'models/{model_name}')
    print(f"¡Listo! Ya tienes {model_name} en la carpeta models.")

    print("Calculando Landscape de Pérdida (PCA)...")
    # Usamos un pequeño batch para evaluar el landscape
    batch_idx = np.random.choice(len(X), 256, replace=False)
    X_batch, y_batch = X[batch_idx], y[batch_idx]

    landscape_data = compute_loss_landscape(model, collector, X_batch, y_batch, grid_size=20, margin=1.5)

    print("Generando video de entrenamiento...")
    render_training_video(collector, labels_dict, landscape_data=landscape_data, output_filename=f'results/{video_name}')
    print(f"¡Video generado con éxito! Revisa results/{video_name}")

if __name__ == '__main__':
    main()
