"""
Attention weight visualisation.

Each saved image contains three panels:
  ┌──────────────────────────┬────────────────┐
  │  Token Attention Heatmap │   Word Cloud   │
  │  (colour ∝ weight)       │  (size ∝ weight│
  ├──────────────────────────┴────────────────┤
  │  Written explanation: prediction, conf.,  │
  │  top tokens, attention focus metric       │
  └───────────────────────────────────────────┘

Public entry points
-------------------
  visualize_attention(tokens, weights, ...)   → single sample, returns Figure
  visualize_batch(model, samples, ...)        → batch inference + save PNGs
  visualize_llm_batch(model, samples, ...)    → same, LLM-embedding path
  plot_training_history(history, ...)         → loss / F1 curves
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    from wordcloud import WordCloud as _WordCloud

    _WC_AVAILABLE = True
except ImportError:
    _WC_AVAILABLE = False


# ── Helpers ───────────────────────────────────────────────────────────────────


def _get_label_name(idx: int, label_names: Optional[List[str]]) -> str:
    if label_names and idx < len(label_names):
        return label_names[idx]
    return str(idx)


def _build_explanation(
    tokens: List[str],
    weights: np.ndarray,
    true_label: Optional[int],
    pred_label: Optional[int],
    label_names: Optional[List[str]],
    probs: Optional[np.ndarray],
    top_k: int = 6,
) -> str:
    """
    Generate a human-readable explanation for a single prediction.

    Covers:
      • What the model predicted and its confidence
      • Whether it matched the ground truth
      • Which tokens received the most attention
      • How focused or diffuse the attention distribution was
    """
    n = len(tokens)
    w = np.asarray(weights[:n], dtype=np.float64)
    lines: List[str] = []

    # ── Prediction / ground truth ─────────────────────────────────────────────
    if pred_label is not None:
        pred_name = _get_label_name(pred_label, label_names)
        conf_str = (
            f"  (confidence: {probs[pred_label] * 100:.1f}%)"
            if probs is not None
            else ""
        )

        if true_label is not None:
            true_name = _get_label_name(true_label, label_names)
            if true_label == pred_label:
                verdict = "  ✓  correct"
            else:
                verdict = f'  ✗  incorrect  —  true label: "{true_name}"'
            lines.append(f"Prediction:       {pred_name}{conf_str}{verdict}")
        else:
            lines.append(f"Prediction:       {pred_name}{conf_str}")

    # Show full class probability distribution if available
    if probs is not None and label_names is not None:
        dist_parts = [
            f"{_get_label_name(i, label_names)}: {p * 100:.1f}%"
            for i, p in enumerate(probs)
            if i < len(label_names)
        ]
        lines.append(f"Class probs:      {',  '.join(dist_parts)}")

    # ── Top-k attended tokens ────────────────────────────────────────────────
    if n > 0:
        top_idx = np.argsort(w)[::-1][:top_k]
        top_parts = [
            f'"{tokens[j]}" ({w[j] * 100:.1f}%)' for j in top_idx if j < n and tokens[j]
        ]
        if top_parts:
            lines.append(f"Top attended:     {',  '.join(top_parts)}")

    # ── Attention focus (entropy-based) ──────────────────────────────────────
    if n > 1:
        w_safe = w + 1e-12
        w_norm = w_safe / w_safe.sum()
        entropy = float(-np.sum(w_norm * np.log(w_norm)))
        max_entropy = math.log(n)
        focus_pct = max(0.0, (1.0 - entropy / max_entropy) * 100)

        if focus_pct >= 70:
            descriptor = "highly concentrated — model relies on a few key tokens"
        elif focus_pct >= 40:
            descriptor = "moderately focused — several tokens share influence"
        else:
            descriptor = "widely distributed — model considers many tokens equally"

        lines.append(f"Attention focus:  {focus_pct:.0f}%  ({descriptor})")

    return "\n".join(lines)


def _draw_heatmap(
    ax: plt.Axes,
    tokens: List[str],
    weights: np.ndarray,
    tokens_per_row: int,
    cell_h: float,
    cell_w: float,
) -> tuple:
    """Draw the token-grid heatmap.  Returns (cmap, norm) for a shared colorbar."""
    n = len(tokens)
    n_cols = min(n, tokens_per_row)
    n_rows = math.ceil(n / n_cols)

    pad = n_rows * n_cols - n
    tokens_padded = tokens + [""] * pad
    weights_padded = np.concatenate([weights, np.zeros(pad)])

    grid_t = np.array(tokens_padded).reshape(n_rows, n_cols)
    grid_w = weights_padded.reshape(n_rows, n_cols)

    cmap = plt.get_cmap("YlOrRd")
    norm = mcolors.Normalize(vmin=0.0, vmax=max(float(weights.max()), 1e-8))

    font_sz = max(6, 10 - n_cols // 4)

    for r in range(n_rows):
        for c in range(n_cols):
            tok = grid_t[r, c]
            w = grid_w[r, c]
            color = cmap(norm(w))
            rect = plt.Rectangle(
                [c, n_rows - r - 1],
                1.0,
                1.0,
                facecolor=color,
                linewidth=0.5,
                edgecolor="white",
            )
            ax.add_patch(rect)
            if tok:
                text_color = "white" if norm(w) > 0.65 else "black"
                ax.text(
                    c + 0.5,
                    n_rows - r - 0.5,
                    tok,
                    ha="center",
                    va="center",
                    fontsize=font_sz,
                    color=text_color,
                    rotation=45 if n_cols > 16 else 0,
                )

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Token Attention Heatmap", fontsize=9, pad=4)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(
        sm,
        ax=ax,
        orientation="horizontal",
        pad=0.02,
        fraction=0.04,
        label="Attention weight",
    )

    return cmap, norm


def _draw_wordcloud(ax: plt.Axes, tokens: List[str], weights: np.ndarray) -> None:
    """Draw a word cloud sized by attention weight into ax."""
    if not _WC_AVAILABLE:
        ax.text(
            0.5,
            0.5,
            "wordcloud\nnot installed\n(pip install wordcloud)",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=9,
            color="grey",
        )
        ax.set_axis_off()
        return

    # Build frequency dict — deduplicate by summing weights for repeated tokens
    freq: Dict[str, float] = {}
    for tok, w in zip(tokens, weights):
        if tok:
            freq[tok] = freq.get(tok, 0.0) + float(w)

    if not freq:
        ax.set_axis_off()
        return

    max_w = max(freq.values())
    cmap = plt.get_cmap("YlOrRd")

    def _color_func(word: str, **_kw) -> str:
        norm_w = min(max(freq.get(word, 0.0) / max(max_w, 1e-8), 0.15), 1.0)
        rgba = cmap(0.2 + 0.8 * norm_w)
        return f"rgb({int(rgba[0]*255)}, {int(rgba[1]*255)}, {int(rgba[2]*255)})"

    wc = _WordCloud(
        width=380,
        height=260,
        background_color="white",
        color_func=_color_func,
        max_words=60,
        relative_scaling=0.6,
        prefer_horizontal=0.85,
        min_font_size=8,
        collocations=False,
    ).generate_from_frequencies(freq)

    ax.imshow(wc, interpolation="bilinear")
    ax.set_title("Attention Word Cloud", fontsize=9, pad=4)
    ax.set_axis_off()


def _draw_explanation(ax: plt.Axes, text: str) -> None:
    """Render the written explanation inside a light-grey box."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.add_patch(
        plt.Rectangle(
            (0, 0),
            1,
            1,
            transform=ax.transAxes,
            facecolor="#f5f5f5",
            linewidth=1,
            edgecolor="#cccccc",
            clip_on=False,
        )
    )

    ax.text(
        0.015,
        0.95,
        "Explanation",
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        color="#333333",
        va="top",
        ha="left",
    )
    ax.text(
        0.015,
        0.78,
        text,
        transform=ax.transAxes,
        fontsize=8.5,
        color="#222222",
        va="top",
        ha="left",
        family="monospace",
        linespacing=1.5,
    )


# ── Core visualisation function ───────────────────────────────────────────────


def visualize_attention(
    tokens: List[str],
    weights: np.ndarray,
    title: str = "Attention Weights",
    save_path: Optional[str] = None,
    tokens_per_row: int = 12,
    cell_h: float = 0.70,
    cell_w: float = 1.40,
    # Enrichment args (all optional — omit for a plain heatmap)
    true_label: Optional[int] = None,
    pred_label: Optional[int] = None,
    label_names: Optional[List[str]] = None,
    probs: Optional[np.ndarray] = None,
    top_k_explanation: int = 6,
) -> plt.Figure:
    """
    Produce a three-panel visualisation for one sample.

    Panels
    ------
    1. Token attention heatmap  — grid of coloured token cells
    2. Attention word cloud     — tokens sized proportionally to attention weight
    3. Written explanation      — prediction, confidence, verdict, top tokens,
                                  attention focus metric

    Panels 2 and 3 appear only when the relevant arguments are supplied.
    Panel 2 is silently replaced by a placeholder if `wordcloud` is not installed.

    Parameters
    ----------
    tokens            : real (non-padded) token strings
    weights           : attention weights aligned to tokens
    title             : suptitle shown above the figure
    save_path         : if given, saves to disk as PNG
    tokens_per_row    : wrap the heatmap after this many columns
    cell_h / cell_w   : inches per heatmap cell
    true_label        : ground-truth class index
    pred_label        : predicted class index
    label_names       : e.g. ["Negative", "Positive"]
    probs             : 1-D softmax probability array (one entry per class)
    top_k_explanation : number of top tokens to list in the explanation
    """
    n = len(tokens)
    weights = np.asarray(weights[:n], dtype=np.float32)

    n_cols = min(n, tokens_per_row)
    n_rows = math.ceil(n / n_cols)

    has_enrichment = any(x is not None for x in (true_label, pred_label, probs))

    # ── Layout ────────────────────────────────────────────────────────────────
    heatmap_w = max(n_cols * cell_w, 4.5)
    heatmap_h = max(n_rows * cell_h, 1.5)
    wc_w = 4.0
    expl_h = 1.8

    fig_w = heatmap_w + wc_w + 0.6
    fig_h = heatmap_h + 1.2 + (expl_h + 0.3 if has_enrichment else 0)

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.suptitle(title, fontsize=9, y=0.99, va="top", wrap=True)

    if has_enrichment:
        outer = gridspec.GridSpec(
            2,
            1,
            figure=fig,
            height_ratios=[heatmap_h + 1.2, expl_h],
            hspace=0.25,
            top=0.94,
            bottom=0.03,
            left=0.02,
            right=0.98,
        )
        inner = gridspec.GridSpecFromSubplotSpec(
            1,
            2,
            subplot_spec=outer[0],
            width_ratios=[heatmap_w, wc_w],
            wspace=0.08,
        )
        ax_heat = fig.add_subplot(inner[0])
        ax_wc = fig.add_subplot(inner[1])
        ax_text = fig.add_subplot(outer[1])
    else:
        gs = gridspec.GridSpec(
            1,
            2,
            figure=fig,
            width_ratios=[heatmap_w, wc_w],
            wspace=0.08,
            top=0.93,
            bottom=0.10,
            left=0.02,
            right=0.98,
        )
        ax_heat = fig.add_subplot(gs[0])
        ax_wc = fig.add_subplot(gs[1])
        ax_text = None

    # ── Draw panels ───────────────────────────────────────────────────────────
    _draw_heatmap(ax_heat, tokens, weights, tokens_per_row, cell_h, cell_w)
    _draw_wordcloud(ax_wc, tokens, weights)

    if has_enrichment and ax_text is not None:
        explanation = _build_explanation(
            tokens,
            weights,
            true_label,
            pred_label,
            label_names,
            probs,
            top_k=top_k_explanation,
        )
        _draw_explanation(ax_text, explanation)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ── Batch inference helpers ───────────────────────────────────────────────────


def visualize_batch(
    model: torch.nn.Module,
    samples: List[str],
    labels: List[int],
    label_names: List[str],
    preprocessor,
    device: str,
    output_dir: str = "visualizations",
    max_samples: int = 5,
) -> None:
    """
    Run inference on raw-text samples (standard vocab path), extract
    attention weights, and save one enriched PNG per sample.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    model.eval()

    for i, (text, label) in enumerate(zip(samples[:max_samples], labels[:max_samples])):
        tokens = preprocessor.get_tokens(text)
        if not tokens:
            print(f"  Sample {i}: empty after preprocessing — skipping.")
            continue

        padded, length = preprocessor.encode_padded(text)
        x = torch.tensor([padded], dtype=torch.long).to(dev)
        l_tensor = torch.tensor([length], dtype=torch.long).to(dev)

        with torch.no_grad():
            logits, alpha = model(x, l_tensor)

        if alpha is None:
            print(f"  Sample {i}: attention disabled — skipping visualisation.")
            continue

        probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
        pred = int(probs.argmax())
        attn_weights = alpha[0, :length].cpu().numpy()

        snippet = text[:70] + ("…" if len(text) > 70 else "")
        title = f'"{snippet}"'

        save_path = f"{output_dir}/sample_{i:02d}.png"
        fig = visualize_attention(
            tokens,
            attn_weights,
            title=title,
            save_path=save_path,
            true_label=label,
            pred_label=pred,
            label_names=label_names,
            probs=probs,
        )
        plt.close(fig)
        print(f"  Saved {save_path}")


def visualize_llm_batch(
    model: torch.nn.Module,
    samples: List[str],
    labels: List[int],
    label_names: List[str],
    embedder,
    device: str,
    output_dir: str = "visualizations",
    max_samples: int = 5,
    max_length: int = 256,
) -> None:
    """Same as visualize_batch but for the LLM-embedding path."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    model.eval()

    for i, (text, label) in enumerate(zip(samples[:max_samples], labels[:max_samples])):
        tokens = embedder.get_tokens(text, max_length=max_length)
        if not tokens:
            continue

        hidden, mask = embedder.embed([text], max_length=max_length)
        length = int(mask[0].sum().item())
        lengths_t = torch.tensor([length], dtype=torch.long).to(dev)
        hidden_t = hidden.to(dev)

        with torch.no_grad():
            logits, alpha = model(hidden_t, lengths_t)

        if alpha is None:
            print(f"  Sample {i}: attention disabled — skipping.")
            continue

        probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
        pred = int(probs.argmax())
        attn_weights = alpha[0, :length].cpu().numpy()
        vis_tokens = tokens[:length]

        snippet = text[:70] + ("…" if len(text) > 70 else "")
        title = f'"{snippet}"'

        save_path = f"{output_dir}/sample_{i:02d}_llm.png"
        fig = visualize_attention(
            vis_tokens,
            attn_weights,
            title=title,
            save_path=save_path,
            true_label=label,
            pred_label=pred,
            label_names=label_names,
            probs=probs,
        )
        plt.close(fig)
        print(f"  Saved {save_path}")


# ── Training history plot ──────────────────────────────────────────────────────


def plot_training_history(
    history: dict,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot loss and macro-F1 curves from the trainer's history dict."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_f1"], label="train")
    axes[1].plot(epochs, history["val_f1"], label="val")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].set_title("Macro F1 Score")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
