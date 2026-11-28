from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn


def _extract_architecture(model: nn.Sequential) -> Tuple[List[int], Dict[int, str], int]:
    """Extract layer sizes, activation functions, and total parameters from a Sequential model."""
    layer_sizes: List[int] = []
    activations: Dict[int, str] = {}
    total_params = sum(p.numel() for p in model.parameters())

    linear_idx = 0
    for layer in model:
        if isinstance(layer, nn.Linear):
            if not layer_sizes:
                layer_sizes.append(layer.in_features)
            layer_sizes.append(layer.out_features)
            linear_idx += 1
        elif linear_idx > 0:
            activations[linear_idx] = layer.__class__.__name__.upper()

    if not layer_sizes:
        raise ValueError("The provided nn.Sequential model does not contain any nn.Linear layers.")

    return layer_sizes, activations, total_params


def plot_sequential(
    model: nn.Sequential,
    save_path: Optional[str] = None,
    show: bool = True,
    dpi: int = 300,
    title: str = "NEURAL NETWORK TOPOLOGY // PYTORCH SEQUENTIAL",
) -> plt.Figure:
    """
    Render a dark-tech, neon-styled architecture diagram of a PyTorch nn.Sequential model.

    Args:
        model: A PyTorch nn.Sequential model containing nn.Linear layers.
        save_path: File path to export the figure (e.g., 'architecture.png' or 'net.svg').
        show: Whether to display the plot window immediately.
        dpi: Resolution in dots per inch when saving raster formats.
        title: Main header text displayed at the top of the HUD.

    Returns:
        The generated matplotlib Figure object.
    """
    layer_sizes, activations, total_params = _extract_architecture(model)

    layer_names = []
    for i in range(len(layer_sizes)):
        if i == 0:
            layer_names.append("INPUT LAYER")
        elif i == len(layer_sizes) - 1:
            layer_names.append("OUTPUT LAYER")
        else:
            layer_names.append(f"HIDDEN {i:02d}")

    unique_acts = list(dict.fromkeys(activations.values()))
    act_summary = ", ".join(unique_acts) if unique_acts else "LINEAR ONLY"

    bg_color = "#0B0F19"
    fig, ax = plt.subplots(figsize=(max(10, len(layer_sizes) * 2.8), 9.5), facecolor=bg_color)
    ax.set_facecolor(bg_color)
    ax.axis("off")

    v_spacing = 1.0 / max(layer_sizes)
    h_spacing = 1.0 / (len(layer_sizes) - 1) if len(layer_sizes) > 1 else 0.5
    node_radius = min(v_spacing, h_spacing) / 3.1

    node_positions = []
    for i, size in enumerate(layer_sizes):
        x = i * h_spacing
        layer_top = v_spacing * (size - 1) / 2.0 + 0.5
        positions = [(x, layer_top - j * v_spacing) for j in range(size)]
        node_positions.append(positions)

    # Background tech grid
    for gx in np.linspace(-0.15, 1.15, 14):
        ax.axvline(gx, color="#1E293B", lw=0.6, alpha=0.5, zorder=0)
    for gy in np.linspace(-0.15, 1.18, 14):
        ax.axhline(gy, color="#1E293B", lw=0.6, alpha=0.5, zorder=0)

    # Synaptic connections with adaptive opacity
    edge_colors = ["#00F5D4", "#38BDF8", "#A855F7", "#F43F5E"]
    for i in range(len(node_positions) - 1):
        c_edge = edge_colors[i % len(edge_colors)]
        num_edges = len(node_positions[i]) * len(node_positions[i + 1])

        dynamic_alpha = float(np.clip(12.0 / num_edges, 0.32, 0.85))
        dynamic_lw = float(np.clip(25.0 / num_edges, 0.9, 2.0))

        for x1, y1 in node_positions[i]:
            for x2, y2 in node_positions[i + 1]:
                ax.plot([x1, x2], [y1, y2], color=c_edge, alpha=dynamic_alpha, lw=dynamic_lw, zorder=1)
                ax.plot([x1, x2], [y1, y2], color=c_edge, alpha=dynamic_alpha * 0.25, lw=dynamic_lw * 3.0, zorder=1)

    # Mini activation curves rendered inside neurons
    t_x = np.linspace(-0.6, 0.6, 25)
    t_tanh = np.tanh(t_x * 2.8) * 0.55
    t_relu = np.maximum(0, t_x) * 0.85 - 0.25
    t_sig = (1 / (1 + np.exp(-t_x * 5))) * 0.9 - 0.45

    # Neurons and HUD labels
    for i, layer in enumerate(node_positions):
        if i == 0:
            neon_color = "#00F5D4"
        elif i == len(node_positions) - 1:
            neon_color = "#FF2A85"
        else:
            neon_color = "#00BBF9"

        ax.plot([i * h_spacing, i * h_spacing], [-0.01, 1.01], color=neon_color, ls=":", lw=0.9, alpha=0.4, zorder=1)
        act_name = activations.get(i, "")

        for x, y in layer:
            ax.add_patch(plt.Circle((x, y), node_radius * 1.65, color=neon_color, alpha=0.14, lw=0, zorder=2))
            ax.add_patch(plt.Circle((x, y), node_radius * 1.25, color=neon_color, alpha=0.28, lw=0, zorder=2))
            ax.add_patch(plt.Circle((x, y), node_radius, facecolor="#0F172A", edgecolor=neon_color, lw=1.6, zorder=3))

            if "TANH" in act_name:
                ax.plot(x + t_x * node_radius, y + t_tanh * node_radius, color="#F8FAFC", lw=1.4, zorder=4)
            elif "RELU" in act_name:
                ax.plot(x + t_x * node_radius, y + t_relu * node_radius, color="#F8FAFC", lw=1.4, zorder=4)
            elif "SIGMOID" in act_name:
                ax.plot(x + t_x * node_radius, y + t_sig * node_radius, color="#F8FAFC", lw=1.4, zorder=4)
            else:
                ax.add_patch(plt.Circle((x, y), node_radius * 0.28, color=neon_color, zorder=4))

        ax.text(
            i * h_spacing, 1.07,
            f"{layer_names[i]}\n[ {layer_sizes[i]} UNITS ]",
            ha="center", va="bottom",
            fontsize=9.5, color=neon_color, fontweight="bold", family="monospace"
        )

        if act_name:
            ax.text(
                i * h_spacing, -0.05,
                f"ƒ(x) = {act_name}",
                ha="center", va="top",
                fontsize=9, color="#0B0F19", fontweight="bold", family="monospace",
                bbox=dict(boxstyle="round,pad=0.35", facecolor=neon_color, edgecolor="white", lw=0.8)
            )

    ax.text(
        0.5, 1.21, title,
        ha="center", va="center", fontsize=14, color="#F8FAFC", fontweight="bold", family="monospace"
    )
    ax.text(
        0.5, 1.165,
        f"ARCHITECTURE: {' -> '.join(map(str, layer_sizes))}  |  PARAMS: {total_params}  |  ACT: {act_summary}",
        ha="center", va="center", fontsize=8.5, color="#94A3B8", family="monospace"
    )

    ax.set_aspect("equal")
    plt.xlim(-0.15, 1.15)
    plt.ylim(-0.15, 1.25)
    plt.tight_layout()

    if save_path:
        fig.savefig(
            save_path,
            dpi=dpi,
            facecolor=fig.get_facecolor(),
            bbox_inches="tight",
            pad_inches=0.2
        )

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
