"""explainability/attention_viz.py — Visualise DARE attention weights.

Produces:
  1. Per-head attention heatmap  (N×N for each of the 4 heads)
  2. Aggregated attention graph  (networkx DiGraph, weighted by mean attention)
  3. Attention rollout           (averaged over heads + layers)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False

try:
    import networkx as nx
    NX_AVAILABLE = True
except ImportError:
    NX_AVAILABLE = False


class AttentionVisualizer:
    """Extract and visualise DARE attention from a trained model.

    Args:
        model: Trained MSDGSTMambaXAI model.
        stock_names: List of N ticker symbols.
        device: Computation device.
    """

    def __init__(
        self,
        model: nn.Module,
        stock_names: List[str],
        device: torch.device,
    ) -> None:
        self.model = model
        self.stock_names = stock_names
        self.device = device
        self.attention_maps: Optional[Dict[str, np.ndarray]] = None

    # ------------------------------------------------------------------
    # Extract attention
    # ------------------------------------------------------------------

    def extract(
        self, data_loader: torch.utils.data.DataLoader, n_batches: int = 10
    ) -> Dict[str, np.ndarray]:
        """Run forward passes and collect DARE attention tensors.

        Returns:
            dict with 'mean_attention' (N, N) and 'per_head' (n_heads, N, N).
        """
        self.model.eval()
        attn_list = []

        with torch.no_grad():
            for i, batch in enumerate(data_loader):
                if i >= n_batches:
                    break
                x = batch[0].to(self.device)  # batch is (x, y, dates) tuple
                maps = self.model.get_attention_maps(x)  # dict keyed by layer name
                if maps:
                    key = list(maps.keys())[0]
                    attn_list.append(maps[key].cpu().numpy())  # (B, heads, N, N)

        if not attn_list:
            logger.warning("No attention maps collected.")
            N = len(self.stock_names)
            self.attention_maps = {
                "mean_attention": np.eye(N),
                "per_head": np.tile(np.eye(N), (4, 1, 1)),
            }
            return self.attention_maps

        stacked = np.concatenate(attn_list, axis=0)  # (total_B, heads, N, N)
        mean_attn = stacked.mean(axis=0)              # (heads, N, N)
        per_head = mean_attn                           # (heads, N, N)
        agg = mean_attn.mean(axis=0)                   # (N, N)

        self.attention_maps = {
            "mean_attention": agg,
            "per_head": per_head,
        }
        logger.info(f"Extracted attention: mean shape {agg.shape}, per-head shape {per_head.shape}")
        return self.attention_maps

    # ------------------------------------------------------------------
    # Visualisations
    # ------------------------------------------------------------------

    def plot_heatmap(self, output_path: str, title: str = "DARE Attention") -> None:
        """Plot N×N attention heatmap (averaged over heads)."""
        if not MPL_AVAILABLE:
            logger.error("matplotlib not available.")
            return
        if self.attention_maps is None:
            raise RuntimeError("Call extract() first.")

        agg = self.attention_maps["mean_attention"]
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(agg, cmap="viridis", aspect="auto", vmin=0)
        plt.colorbar(im, ax=ax, label="Attention weight")
        ax.set_xticks(range(len(self.stock_names)))
        ax.set_yticks(range(len(self.stock_names)))
        ax.set_xticklabels(self.stock_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(self.stock_names, fontsize=8)
        ax.set_xlabel("Key stock")
        ax.set_ylabel("Query stock")
        ax.set_title(title)
        plt.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Attention heatmap saved to {output_path}")

    def plot_per_head_heatmap(self, output_path: str) -> None:
        """Plot one subplot per attention head."""
        if not MPL_AVAILABLE:
            return
        if self.attention_maps is None:
            raise RuntimeError("Call extract() first.")

        per_head = self.attention_maps["per_head"]  # (heads, N, N)
        n_heads = per_head.shape[0]
        cols = min(4, n_heads)
        rows = (n_heads + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
        axes = np.array(axes).flatten()

        for h in range(n_heads):
            ax = axes[h]
            im = ax.imshow(per_head[h], cmap="viridis", aspect="auto", vmin=0)
            plt.colorbar(im, ax=ax)
            ax.set_title(f"Head {h + 1}", fontsize=9)
            ax.set_xticks(range(len(self.stock_names)))
            ax.set_yticks(range(len(self.stock_names)))
            ax.set_xticklabels(self.stock_names, rotation=45, ha="right", fontsize=6)
            ax.set_yticklabels(self.stock_names, fontsize=6)

        for h in range(n_heads, len(axes)):
            axes[h].set_visible(False)

        plt.suptitle("DARE Per-Head Attention", fontsize=12)
        plt.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Per-head heatmap saved to {output_path}")

    def build_graph(
        self, threshold: float = 0.05
    ) -> "nx.DiGraph":  # type: ignore[name-defined]
        """Build a networkx DiGraph from the attention matrix.

        Edges are added where attention > threshold.
        """
        if not NX_AVAILABLE:
            logger.error("networkx not available.")
            return None
        if self.attention_maps is None:
            raise RuntimeError("Call extract() first.")

        agg = self.attention_maps["mean_attention"]
        G = nx.DiGraph()
        for name in self.stock_names:
            G.add_node(name)
        N = len(self.stock_names)
        for i in range(N):
            for j in range(N):
                if i != j and agg[i, j] > threshold:
                    G.add_edge(self.stock_names[i], self.stock_names[j], weight=float(agg[i, j]))
        return G

    def plot_graph(self, output_path: str, threshold: float = 0.05) -> None:
        """Plot the attention DiGraph using networkx spring layout."""
        if not MPL_AVAILABLE or not NX_AVAILABLE:
            return

        G = self.build_graph(threshold=threshold)
        if G is None or G.number_of_edges() == 0:
            logger.warning("No edges above threshold; skipping graph plot.")
            return

        weights = [G[u][v]["weight"] for u, v in G.edges()]
        max_w = max(weights) if weights else 1.0

        fig, ax = plt.subplots(figsize=(10, 8))
        pos = nx.spring_layout(G, seed=42, k=1.5)
        nx.draw_networkx_nodes(G, pos, node_size=600, node_color="#4C72B0", ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
        nx.draw_networkx_edges(
            G,
            pos,
            width=[3 * w / max_w for w in weights],
            alpha=0.7,
            arrows=True,
            arrowsize=15,
            edge_color=weights,
            edge_cmap=plt.cm.plasma,
            ax=ax,
        )
        ax.set_title(f"DARE Stock Attention Graph (threshold={threshold})")
        ax.axis("off")
        plt.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Attention graph saved to {output_path}")

    def compute_attention_rollout(self) -> np.ndarray:
        """Compute attention rollout: multiply attention across layers.

        When only one DARE layer is used this simply returns the mean attention.
        Returns:
            (N, N) rollout matrix.
        """
        if self.attention_maps is None:
            raise RuntimeError("Call extract() first.")
        # Add identity residual connection, normalise rows
        agg = self.attention_maps["mean_attention"]
        N = agg.shape[0]
        # Residual connection: A_hat = 0.5 * A + 0.5 * I
        A_hat = 0.5 * agg + 0.5 * np.eye(N)
        # Row-normalise
        row_sums = A_hat.sum(axis=1, keepdims=True)
        rollout = A_hat / (row_sums + 1e-12)
        return rollout

    def save(self, output_dir: str) -> None:
        if self.attention_maps is None:
            return
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "attention_mean.npy", self.attention_maps["mean_attention"])
        np.save(out / "attention_per_head.npy", self.attention_maps["per_head"])
        logger.info(f"Attention arrays saved to {out}")
