import numpy as np
import cv2
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import nnfs
from nn import create_data_mnist

nnfs.init()

print("Cargando el dataset Fashion MNIST...")
X, y, X_test, y_test = create_data_mnist('../data')

# 0: 'T-shirt/top', 1: 'Trouser', 2: 'Pullover', 3: 'Dress', 4: 'Coat'
# 5: 'Sandal', 6: 'Shirt', 7: 'Sneaker', 8: 'Bag', 9: 'Ankle boot'

# Guardar una zapatilla (Sneaker)
for i in range(len(y_test)):
    if y_test[i] == 7:  # Sneaker
        cv2.imwrite('../samples/sneaker.png', X_test[i])
        print("Guardado '../samples/sneaker.png'")
        break

# Guardar una camiseta (T-shirt)
for i in range(len(y_test)):
    if y_test[i] == 0:  # T-shirt/top
        cv2.imwrite('../samples/tshirt.png', X_test[i])
        print("Guardado '../samples/tshirt.png'")
        break

# Guardar un bolso (Bag)
for i in range(len(y_test)):
    if y_test[i] == 8:  # Bag
        cv2.imwrite('../samples/bag.png', X_test[i])
        print("Guardado '../samples/bag.png'")
        break
