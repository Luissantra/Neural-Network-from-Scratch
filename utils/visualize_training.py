import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA
import copy
from nn import Layer_Dense
import platform
import warnings

class TrainingCollector:
    def __init__(self, record_every=20):
        self.record_every = record_every
        
        self.history = {
            'epochs': [],
            'steps': [],
            'loss': [],
            'accuracy': [],
            'weights_flat': [],
            'mean_grad_mags': [], # list of dicts {layer_idx: mean_mag}
            'dinputs_sample': [], # For the network graph
            'dweights_sample': [], # For the network graph
            'activations_sample': [], # For the network graph
            'input_sample': [],
            'pred_sample': [],
            # New fields for epoch metrics
            'epoch_indices': [],
            'epoch_train_loss': [],
            'epoch_train_acc': [],
            'epoch_val_loss': [],
            'epoch_val_acc': []
        }
        
    def on_epoch_end(self, epoch, train_loss, train_acc, val_loss, val_acc):
        self.history['epoch_indices'].append(epoch)
        self.history['epoch_train_loss'].append(train_loss)
        self.history['epoch_train_acc'].append(train_acc)
        self.history['epoch_val_loss'].append(val_loss)
        self.history['epoch_val_acc'].append(val_acc)
        
    def __call__(self, model, epoch, step, loss, accuracy, batch_X, batch_y):
        if step % self.record_every != 0:
            return
            
        self.history['epochs'].append(epoch)
        self.history['steps'].append(step)
        self.history['loss'].append(loss)
        self.history['accuracy'].append(accuracy)
        
        # Flatten all weights for PCA
        flat_w = []
        grad_mags = {}
        dweights = []
        activations = []
        
        for idx, layer in enumerate(model.trainable_layers):
            flat_w.append(layer.weights.flatten())
            grad_mags[idx] = np.mean(np.abs(layer.dweights))
            dweights.append(layer.dweights.copy())
            
        self.history['weights_flat'].append(np.concatenate(flat_w))
        self.history['mean_grad_mags'].append(grad_mags)
        self.history['dweights_sample'].append(dweights)
        
        # Capture activations and dinputs for the network graph visualization
        # We'll just take the first sample in the batch
        self.history['input_sample'].append(batch_X[0].copy())
        
        acts = []
        dinps = []
        for layer in model.layers:
            if "Activation" in layer.__class__.__name__:
                acts.append(layer.output[0].copy())
            if isinstance(layer, Layer_Dense):
                if hasattr(layer, 'dinputs'):
                    # The gradient flowing into the dense layer
                    dinps.append(layer.dinputs[0].copy())
                    
        self.history['activations_sample'].append(acts)
        
        # The input gradients flowing back to the input
        if hasattr(model.input_layer, 'output'):
            # The very first layer's dinputs is often not calculated unless we explicitly need it.
            # But the first dense layer's dinputs is the gradient w.r.t the input image.
            # Let's collect the dinputs of all dense layers
            dinps_all = []
            for layer in model.layers:
                if isinstance(layer, Layer_Dense):
                    if hasattr(layer, 'dinputs'):
                        dinps_all.append(layer.dinputs[0].copy())
                    else:
                        dinps_all.append(np.zeros_like(layer.inputs[0]))
            self.history['dinputs_sample'].append(dinps_all)
            
        preds = model.output_layer_activation.predictions(model.layers[-1].output)
        self.history['pred_sample'].append(preds[0])

def compute_loss_landscape(model, collector, batch_X, batch_y, grid_size=20, margin=1.5):
    print("Computing PCA for loss landscape...")
    weights_matrix = np.array(collector.history['weights_flat'])
    pca = PCA(n_components=2)
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pca.fit(weights_matrix)
        # Project weights onto the 2D plane
        projected = pca.transform(weights_matrix)
    
    # Define grid boundaries
    x_min, x_max = projected[:, 0].min(), projected[:, 0].max()
    y_min, y_max = projected[:, 1].min(), projected[:, 1].max()
    
    # Add margin
    dx = (x_max - x_min) * (margin - 1.0) / 2
    dy = (y_max - y_min) * (margin - 1.0) / 2
    x_min -= dx; x_max += dx
    y_min -= dy; y_max += dy
    
    # In case the movement is very small (e.g. 0)
    if x_max == x_min: x_min -= 1; x_max += 1
    if y_max == y_min: y_min -= 1; y_max += 1
    
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, grid_size),
                         np.linspace(y_min, y_max, grid_size))
                         
    # Calculate loss over grid
    print(f"Evaluating loss over a {grid_size}x{grid_size} grid (this might take a minute)...")
    Z = np.zeros_like(xx)
    
    original_weights = [layer.weights.copy() for layer in model.trainable_layers]
    
    for i in range(grid_size):
        for j in range(grid_size):
            # Reconstruct weights from 2D coordinates
            # W_approx = mean + PC1 * x + PC2 * y
            w_flat = pca.mean_ + pca.components_[0] * xx[i, j] + pca.components_[1] * yy[i, j]
            
            # Set weights in model
            offset = 0
            for layer in model.trainable_layers:
                size = layer.weights.size
                shape = layer.weights.shape
                layer.weights = w_flat[offset:offset+size].reshape(shape)
                offset += size
                
            # Evaluate loss (forward pass only)
            output = model.forward(batch_X, training=False)
            loss_val = model.loss.calculate(output, batch_y)
            Z[i, j] = loss_val
            
    # Restore original weights
    for layer, w in zip(model.trainable_layers, original_weights):
        layer.weights = w
        
    return xx, yy, Z, projected
    

def render_training_video(collector, labels_dict, landscape_data=None, output_filename='training_visualization.mp4'):
    print("Preparing separate video rendering...")
    
    matplotlib.use('Agg') # Off-screen rendering
    plt.style.use('dark_background')
    
    n_frames = len(collector.history['loss'])
    
    xx, yy, Z, projected = None, None, None, None
    if landscape_data:
        xx, yy, Z, projected = landscape_data
        
    # Helper to save animation explicitly as GIF but incredibly fast using FFMpeg!
    def save_animation(ani, filename, fps=15):
        gif_filename = filename.replace('.mp4', '.gif')
        mp4_filename = filename.replace('.gif', '.mp4')
        print(f"Rendering {gif_filename} (Hardware Accelerated)...")
        
        import os
        if os.path.exists(mp4_filename):
            os.remove(mp4_filename)
        if os.path.exists(gif_filename):
            os.remove(gif_filename)
            
        try:
            # Setting codec directly prevents conflict with matplotlib's default 'h264'
            extra_args = ['-y', '-pix_fmt', 'yuv420p']
            codec = 'h264_videotoolbox' if platform.system() == 'Darwin' else 'libx264'
            writer = matplotlib.animation.FFMpegWriter(fps=fps, codec=codec, metadata=dict(artist='Antigravity'), bitrate=5000, extra_args=extra_args)
            ani.save(mp4_filename, writer=writer, dpi=200)
            
            # Convert the fast MP4 to the requested GIF using ffmpeg
            import subprocess
            subprocess.run(['ffmpeg', '-y', '-i', mp4_filename, '-vf', 'split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse', gif_filename], 
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
            # Clean up the MP4, leaving "just a gif"
            if os.path.exists(mp4_filename):
                os.remove(mp4_filename)
                
            print(f"Animation saved to {gif_filename}")
        except Exception as e:
            print(f"Fast GIF failed: {e}. Falling back to slow PillowWriter...")
            writer = matplotlib.animation.PillowWriter(fps=fps)
            ani.save(gif_filename, writer=writer, dpi=200)

    base_name = output_filename.replace('.mp4', '').replace('.gif', '')

    # --- 1. Static Metrics Plot ---
    print("Generating static metrics plot...")
    fig_metrics = plt.figure(figsize=(14, 6))
    fig_metrics.patch.set_facecolor('#0d1117')
    
    fig_metrics.suptitle("Neural Network Training Metrics", color='white', fontsize=18, fontweight='bold', y=0.98)
    
    ax_loss = fig_metrics.add_subplot(121)
    ax_acc = fig_metrics.add_subplot(122)
    
    ax_loss.set_facecolor('#0d1117')
    ax_loss.set_title("Loss over Epochs", color='white', fontsize=15, pad=10)
    ax_loss.grid(True, color='#2a303c', linestyle='-', alpha=0.5)
    ax_loss.spines['top'].set_visible(False)
    ax_loss.spines['right'].set_visible(False)
    ax_loss.spines['left'].set_color('#2a303c')
    ax_loss.spines['bottom'].set_color('#2a303c')
    
    losses = collector.history['loss']
    epoch_indices = collector.history['epoch_indices']
    
    def moving_average(a, n=15):
        if len(a) == 0: return a
        out = np.zeros_like(a, dtype=float)
        cumsum = np.cumsum(a)
        if len(a) < n:
            out[:] = cumsum / np.arange(1, len(a) + 1)
            return out
        out[:n] = cumsum[:n] / np.arange(1, n + 1)
        out[n:] = (cumsum[n:] - cumsum[:-n]) / n
        return out
        
    smooth_losses = moving_average(losses)
    
    max_epoch = epoch_indices[-1] if len(epoch_indices) > 0 else 100
    scaled_steps = np.linspace(0, max_epoch, len(losses))
    
    ax_loss.plot(scaled_steps, smooth_losses, color='#882244', label='Step Loss (Smooth)', linewidth=2, alpha=0.8)
    ax_loss.fill_between(scaled_steps, smooth_losses, alpha=0.1, color='#882244')
    
    if len(epoch_indices) > 0:
        ax_loss.plot(epoch_indices, collector.history['epoch_train_loss'], color='#ff3366', label='Train Loss', linewidth=2)
        if collector.history['epoch_val_loss'][0] is not None:
            ax_loss.plot(epoch_indices, collector.history['epoch_val_loss'], color='#ff00ff', label='Val Loss', linewidth=2)
            
        ax_loss.set_xlim(0, max_epoch)
            
    ax_loss.set_ylabel('Loss Value', color='#a0a0a0', fontsize=12, labelpad=10)
    ax_loss.set_xlabel('Epochs', color='#a0a0a0', fontsize=12, labelpad=10)
    ax_loss.tick_params(axis='both', colors='#a0a0a0', labelsize=11)
    ax_loss.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, facecolor='#0d1117', edgecolor='#2a303c', labelcolor='white', fontsize=11, framealpha=0.8, fancybox=True, borderpad=1)
    
    # Accuracy Plot
    ax_acc.set_facecolor('#0d1117')
    ax_acc.set_title("Accuracy over Epochs", color='white', fontsize=15, pad=10)
    ax_acc.grid(True, color='#2a303c', linestyle='-', alpha=0.5)
    ax_acc.spines['top'].set_visible(False)
    ax_acc.spines['right'].set_visible(False)
    ax_acc.spines['left'].set_color('#2a303c')
    ax_acc.spines['bottom'].set_color('#2a303c')
    
    accs = collector.history['accuracy']
    smooth_accs = moving_average(accs)
    ax_acc.plot(scaled_steps, smooth_accs, color='#005588', label='Step Acc (Smooth)', linewidth=2, alpha=0.8)
    ax_acc.fill_between(scaled_steps, smooth_accs, alpha=0.1, color='#005588')
    
    if len(epoch_indices) > 0:
        ax_acc.plot(epoch_indices, collector.history['epoch_train_acc'], color='#00aaff', label='Train Acc', linewidth=2)
        if collector.history['epoch_val_acc'][0] is not None:
            ax_acc.plot(epoch_indices, collector.history['epoch_val_acc'], color='#00ff00', label='Val Acc', linewidth=2)
            
        ax_acc.set_xlim(0, max_epoch)
        
    ax_acc.set_ylabel('Accuracy Score', color='#a0a0a0', fontsize=12, labelpad=10)
    ax_acc.set_xlabel('Epochs', color='#a0a0a0', fontsize=12, labelpad=10)
    ax_acc.tick_params(axis='both', colors='#a0a0a0', labelsize=11)
    ax_acc.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, facecolor='#0d1117', edgecolor='#2a303c', labelcolor='white', fontsize=11, framealpha=0.8, fancybox=True, borderpad=1)
    
    fig_metrics.tight_layout(rect=[0, 0, 1, 0.95])
    # Adjust bottom to make room for legend below
    fig_metrics.subplots_adjust(bottom=0.25)
    
    static_metrics_path = f"{base_name}_metrics.png"
    plt.savefig(static_metrics_path, dpi=300, facecolor=fig_metrics.get_facecolor(), bbox_inches='tight')
    plt.close(fig_metrics)
    print(f"Static plot saved to {static_metrics_path}")

    # --- 2. Loss Landscape Video ---
    if landscape_data is not None:
        fig_land = plt.figure(figsize=(10, 8))
        fig_land.patch.set_facecolor('#0d1117')
        ax_land = fig_land.add_subplot(111, projection='3d')
        
        ax_land.set_facecolor('#0d1117')
        
        # Hide panes and axes to make it look clean
        ax_land.xaxis.pane.fill = False
        ax_land.yaxis.pane.fill = False
        ax_land.zaxis.pane.fill = False
        ax_land.xaxis.pane.set_edgecolor('none')
        ax_land.yaxis.pane.set_edgecolor('none')
        ax_land.zaxis.pane.set_edgecolor('none')
        ax_land.grid(False)
        ax_land.set_xticks([])
        ax_land.set_yticks([])
        ax_land.set_zticks([])

        # Title
        ax_land.set_title("Gradient Descent Landscape", color='white', fontsize=18, pad=15)

        import scipy.interpolate
        x_unq = xx[0, :]
        y_unq = yy[:, 0]
        
        f = scipy.interpolate.RectBivariateSpline(y_unq, x_unq, Z)
        x_fine = np.linspace(x_unq.min(), x_unq.max(), 100)
        y_fine = np.linspace(y_unq.min(), y_unq.max(), 100)
        xx_fine, yy_fine = np.meshgrid(x_fine, y_fine)
        Z_fine = f(y_fine, x_fine)

        # Draw the surface with a cool colormap
        ax_land.plot_surface(xx_fine, yy_fine, Z_fine, cmap='viridis', alpha=0.85, edgecolor='none', antialiased=True)
        
        # Draw contour lines projected on the floor
        z_min, z_max = np.min(Z_fine), np.max(Z_fine)
        z_floor = z_min - (z_max - z_min) * 0.1
        ax_land.set_zlim(z_floor, z_max)
        ax_land.contour(xx_fine, yy_fine, Z_fine, zdir='z', offset=z_floor, cmap='viridis', alpha=0.4, levels=20)

        # Glowing trajectory
        traj_lines = []
        for w, a in [(6, 0.2), (4, 0.4), (2, 0.8), (1, 1.0)]:
            line, = ax_land.plot([], [], [], color='#00ffcc', linewidth=w, alpha=a, zorder=5)
            traj_lines.append(line)
            
        # Glowing ball
        ball_glow, = ax_land.plot([], [], [], marker='o', color='#ff3366', markersize=16, alpha=0.3, zorder=9, linestyle='None')
        ball, = ax_land.plot([], [], [], marker='o', color='white', markersize=8, zorder=10, markeredgecolor='#ff3366', markeredgewidth=2, linestyle='None')
        
        # Shadow on the floor
        shadow, = ax_land.plot([], [], [], marker='o', color='black', markersize=8, alpha=0.5, zorder=1, linestyle='None')

        fig_land.tight_layout()

        # Smooth trajectory for X, Y, and Z to avoid sawtooth jumping
        raw_loss = collector.history['loss']
        raw_x = projected[:, 0]
        raw_y = projected[:, 1]
        
        smooth_loss = []
        smooth_x = []
        smooth_y = []
        
        # Simple moving average to smooth the ball's trajectory (larger window = smoother)
        window = max(5, len(raw_loss) // 15)
        for i in range(len(raw_loss)):
            start_idx = max(0, i - window + 1)
            smooth_loss.append(np.mean(raw_loss[start_idx:i+1]))
            smooth_x.append(np.mean(raw_x[start_idx:i+1]))
            smooth_y.append(np.mean(raw_y[start_idx:i+1]))
            
        def update_land(frame):
            traj_x = smooth_x[:frame+1]
            traj_y = smooth_y[:frame+1]
            traj_z = smooth_loss[:frame+1]
            
            for line in traj_lines:
                line.set_data(traj_x, traj_y)
                line.set_3d_properties(traj_z)
            
            ball_glow.set_data([traj_x[-1]], [traj_y[-1]])
            ball_glow.set_3d_properties([traj_z[-1]])
            
            ball.set_data([traj_x[-1]], [traj_y[-1]])
            ball.set_3d_properties([traj_z[-1]])
            
            shadow.set_data([traj_x[-1]], [traj_y[-1]])
            shadow.set_3d_properties([z_floor])
            
            # Slow rotation
            ax_land.view_init(elev=30, azim=45 + (frame * 360 / max(1, n_frames)) * 0.3)
            return traj_lines + [ball_glow, ball, shadow]

        ani_land = FuncAnimation(fig_land, update_land, frames=n_frames, blit=False)
        save_animation(ani_land, f"{base_name}_landscape.mp4")
        plt.close(fig_land)

    # --- 4. Network Graph Video ---
    fig_net = plt.figure(figsize=(10, 6))
    fig_net.patch.set_facecolor('#0d1117')
    ax_net = fig_net.add_subplot(111)

    ax_net.set_facecolor('#0d1117')
    ax_net.axis('off')
    title_text = ax_net.set_title("Backprop Flow", color='white', fontsize=18, pad=10)
    
    img_left, img_right, img_bottom, img_top = 0.05, 0.20, 0.35, 0.65
    rect = plt.Rectangle((img_left, img_bottom), img_right-img_left, img_top-img_bottom, fill=False, edgecolor='white', linewidth=1.5, zorder=11)
    ax_net.add_patch(rect)
    img_artist = ax_net.imshow(np.zeros((28,28)), cmap='gray', vmin=0, vmax=255, extent=[img_left, img_right, img_bottom, img_top], aspect='auto', zorder=10)
    
    lc_artist = LineCollection([], zorder=1)
    ax_net.add_collection(lc_artist)
    scatter_artist = ax_net.scatter([], [], s=200, zorder=5, edgecolors='#ffffff', linewidth=0.5, cmap=plt.cm.magma)
    
    ax_net.set_xlim(0, 1.0)
    ax_net.set_ylim(0, 1.0)
    fig_net.tight_layout()

    def update_net(frame):
        input_img = collector.history['input_sample'][frame]
        pred_idx = collector.history['pred_sample'][frame]
        pred_label = labels_dict[pred_idx] if pred_idx in labels_dict else str(pred_idx)
        
        title_text.set_text(f"Backprop Flow | Pred: {pred_label}")
        
        img_28x28 = ((input_img + 1) * 127.5).astype(np.uint8).reshape(28, 28)
        img_artist.set_data(img_28x28)
        
        acts = collector.history['activations_sample'][frame]
        dinps = collector.history['dinputs_sample'][frame]
        dw_layers = collector.history['dweights_sample'][frame]
        
        layer_xs = np.linspace(0.35, 0.9, len(acts))
        
        lines = []
        colors = []
        nodes_x, nodes_y, nodes_color = [], [], []
        
        for i, act in enumerate(acts):
            n_neurons = len(act)
            y_space = np.linspace(0.1, 0.9, n_neurons)
            
            err_mag = np.abs(dinps[i]) if i < len(dinps) else np.zeros_like(act)
            max_err = np.max(err_mag) if np.max(err_mag) > 0 else 1
            norm_err = np.clip(err_mag / max_err, 0, 1)
            
            nodes_x.extend([layer_xs[i]] * n_neurons)
            nodes_y.extend(y_space)
            nodes_color.extend(norm_err)
                
            if i > 0:
                prev_y_space = np.linspace(0.1, 0.9, len(acts[i-1]))
                dweights_mat = dw_layers[i]
                
                max_dw = np.max(np.abs(dweights_mat)) if np.max(np.abs(dweights_mat)) > 0 else 1
                for src_idx, y_src in enumerate(prev_y_space):
                    for dst_idx, y_dst in enumerate(y_space):
                        dw_val = dweights_mat[src_idx, dst_idx]
                        if abs(dw_val) / max_dw > 0.1:
                            lines.append([(layer_xs[i-1], y_src), (layer_xs[i], y_dst)])
                            color_rgb = (1.0, 0.0, 0.0) if dw_val < 0 else (0.0, 1.0, 0.0)
                            alpha = min(0.8, abs(dw_val) / max_dw)
                            colors.append((*color_rgb, alpha))
                            
        if len(acts) > 0:
            y1_img = np.linspace(img_bottom, img_top, 10)
            y2_h1 = np.linspace(0.1, 0.9, len(acts[0]))
            for y_src in y1_img:
                for y_dst in y2_h1:
                    lines.append([(img_right, y_src), (layer_xs[0], y_dst)])
                    colors.append((0.5, 0.5, 0.5, 0.1))

        lc_artist.set_segments(lines)
        lc_artist.set_color(colors)
        
        scatter_artist.set_offsets(np.column_stack([nodes_x, nodes_y]))
        scatter_artist.set_array(np.array(nodes_color))
        
        return title_text, img_artist, lc_artist, scatter_artist

    ani_net = FuncAnimation(fig_net, update_net, frames=n_frames, blit=False)
    save_animation(ani_net, f"{base_name}_network.mp4", fps=1)
    plt.close(fig_net)
