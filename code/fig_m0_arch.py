"""Draws the M0 architecture diagram (Figure 3)."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

blocks = [  # (name, operation, output shape, params, MACs)
    ("Input", "spectrum,\n128 bands", "1 × 128", "–", "–"),
    ("Conv1d + tanh", "20 kernels,\nsize 15, stride 1", "20 × 114", "320", "36,480"),
    ("MaxPool1d", "size 3", "20 × 38", "0", "0"),
    ("Flatten", "", "760", "0", "0"),
    ("FC + tanh", "64 units", "64", "48,704", "48,704"),
    ("FC (output)", "2 units", "2 logits", "130", "130"),
]
fig, ax = plt.subplots(figsize=(7.6, 2.3)); ax.set_xlim(0, 6); ax.set_ylim(-0.12, 2.5); ax.axis("off")
blue, light, ink, grey = "#2370cd", "#e7f1fb", "#1a1a1a", "#555555"
for i, (name, op, shape, p, m) in enumerate(blocks):
    x = i + 0.08; w = 0.84
    ax.add_patch(FancyBboxPatch((x, 1.15), w, 1.25, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=light if i else "white", ec=blue, lw=1.3))
    ax.text(x + w / 2, 2.17, name, ha="center", va="center", fontsize=8.6, weight="bold", color=ink)
    if op: ax.text(x + w / 2, 1.78, op, ha="center", va="center", fontsize=7.6, color=ink)
    ax.text(x + w / 2, 1.3, shape, ha="center", va="center", fontsize=8, color=blue, weight="bold")
    ax.text(x + w / 2, 0.82, f"params {p}", ha="center", va="center", fontsize=7.4, color=grey)
    ax.text(x + w / 2, 0.55, f"MACs {m}", ha="center", va="center", fontsize=7.4, color=grey)
    if i < len(blocks) - 1:
        ax.annotate("", xy=(i + 1.08, 1.78), xytext=(i + 0.92, 1.78), arrowprops=dict(arrowstyle="->", color=grey, lw=1.2))
ax.text(3, 0.05, "Total: 49,154 parameters · 85,314 MACs per spectrum (torchinfo)\nOutput: argmax of the 2 logits → pure / adulterated",
        ha="center", fontsize=8, color=ink)
plt.tight_layout(); plt.savefig("fig3_m0_architecture.png", dpi=200); print("saved")
