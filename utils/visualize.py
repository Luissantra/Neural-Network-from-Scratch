import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from nn import Layer_Dense

def draw_neural_network(model, input_image, labels_dict):
    """
    Draws an interactive node-and-link graph of the neural network.
    Shows the input image on the left, hidden layers in the middle, and output on the right.
    Neurons glow based on their activations.
    """
    # Perform a forward pass
    confidences = model.predict(input_image)
    predictions = model.output_layer_activation.predictions(confidences)
    predicted_label = labels_dict[predictions[0]]

    # Extract activations
    hidden_activations = []
    dense_layers = []
    
    for layer in model.layers:
        if isinstance(layer, Layer_Dense):
            dense_layers.append(layer)
        elif "Activation" in layer.__class__.__name__:
            hidden_activations.append(layer.output[0])
            
    # The last activation is the output layer (Softmax)
    output_activations = hidden_activations[-1]
    hidden_activations = hidden_activations[:-1]

    # Setup the plot
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#0d1117')
    ax.axis('off')
    
    # 1. Draw Input Image directly on the main axes
    img_28x28 = ((input_image[0] + 1) * 127.5).astype(np.uint8).reshape(28, 28)
    
    img_left, img_right = 0.05, 0.20
    img_bottom, img_top = 0.35, 0.65
    ax.imshow(img_28x28, cmap='gray', extent=[img_left, img_right, img_bottom, img_top], aspect='auto', zorder=10)
    
    # Add a border to the image
    rect = plt.Rectangle((img_left, img_bottom), img_right-img_left, img_top-img_bottom, 
                         fill=False, edgecolor='#ffffff', linewidth=1, zorder=11)
    ax.add_patch(rect)
    ax.text((img_left+img_right)/2, img_top + 0.03, "Input (28x28)", color='#8b949e', fontsize=12, ha='center')

    # 2. Setup Node Coordinates
    activations = [*hidden_activations, output_activations]
    num_layers = len(activations)
    layer_xs = np.linspace(0.35, 0.85, num_layers)
    
    nodes_x = []
    nodes_y = []
    nodes_color = []
    layer_positions = []

    for i, act in enumerate(activations):
        n_neurons = len(act)
        max_act = np.max(act) if np.max(act) > 0 else 1
        norm_act = np.clip(act / max_act, 0, 1)
        
        y_space = np.linspace(0.1, 0.9, n_neurons)
        layer_positions.append(y_space)
        
        for j in range(n_neurons):
            nodes_x.append(layer_xs[i])
            nodes_y.append(y_space[j])
            nodes_color.append(norm_act[j])

    # Column Titles
    for i, x_pos in enumerate(layer_xs):
        if i == num_layers - 1:
            title = f"Output ({len(activations[i])})"
        else:
            title = f"Hidden {i+1} ({len(activations[i])})"
        ax.text(x_pos, 0.95, title, ha='center', color='#8b949e', fontsize=12)

    # 3. Draw Connections (Lines)
    lines = []
    colors = []
    alphas = []
    
    # Image to Hidden 1
    y1_img = np.linspace(img_bottom, img_top, 15)
    y2_h1 = layer_positions[0]
    for y_src in y1_img:
        for y_dst in y2_h1:
            lines.append([(img_right, y_src), (layer_xs[0], y_dst)])
            colors.append((0.6, 0.6, 0.6)) 
            alphas.append(0.04)

    # Hidden to Hidden/Output
    for i in range(num_layers - 1):
        y1 = layer_positions[i]
        y2 = layer_positions[i+1]
        weights = dense_layers[i+1].weights
        
        for src_idx, y_src in enumerate(y1):
            act = activations[i][src_idx]
            # Only draw if activation is somewhat present to reduce clutter
            if act <= 0.01:
                continue
                
            for dst_idx, y_dst in enumerate(y2):
                weight = weights[src_idx, dst_idx]
                lines.append([(layer_xs[i], y_src), (layer_xs[i+1], y_dst)])
                color = (0.0, 1.0, 0.8) if weight > 0 else (1.0, 0.0, 0.4)
                colors.append(color)
                alphas.append(min(0.6, max(0.02, abs(weight) * act * 0.8)))

    lc = LineCollection(lines, colors=colors, linewidths=1.2, alpha=alphas, zorder=1)
    ax.add_collection(lc)

    # 4. Scatter plot for neurons (Glowing effect)
    cmap = plt.cm.inferno
    # Outer glow
    ax.scatter(nodes_x, nodes_y, c=nodes_color, cmap=cmap, s=350, alpha=0.3, zorder=4)
    # Inner solid
    ax.scatter(nodes_x, nodes_y, c=nodes_color, cmap=cmap, s=80, zorder=5, edgecolors='#ffffff', linewidth=0.8)

    # 5. Draw Labels for Output Layer
    for j in range(len(output_activations)):
        prob = output_activations[j] * 100
        label_text = f"{labels_dict[j]} ({prob:.1f}%)"
        
        is_pred = (j == predictions[0])
        weight_font = 'bold' if is_pred else 'normal'
        color_font = '#00ff41' if is_pred else '#c9d1d9'
        size_font = 13 if is_pred else 11
        
        ax.text(layer_xs[-1] + 0.03, layer_positions[-1][j], label_text, 
                verticalalignment='center', fontsize=size_font, weight=weight_font, color=color_font)

    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.0, 1.0)
    fig.suptitle(f"Network Activations | Prediction: {predicted_label}", fontsize=22, fontweight='bold', color='white', y=0.96)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.85) # give space for suptitle
    plt.show()
