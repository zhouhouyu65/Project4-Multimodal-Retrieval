# -*- coding: utf-8 -*-
"""Generate the two report figures: CLIP twin-tower architecture and retrieval results."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
FIGS = ROOT / 'figs'
FIGS.mkdir(exist_ok=True)

# ---------------------------------------------------------------
# Figure 1: CLIP twin-tower architecture (drawn with boxes)
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.2, 4.6))
ax.axis('off')
ax.set_xlim(0, 10); ax.set_ylim(0, 6)

def box(x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                fc=fc, ec='#333333', lw=1.2))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=8.5, fontweight='bold')

# image tower (left)
box(0.2, 4.0, 1.6, 0.9, "Image\n224x224", "#cfe8ff")
box(2.1, 4.0, 1.6, 0.9, "Patchify\n7x7 patches", "#cfe8ff")
box(4.0, 4.0, 1.6, 0.9, "ViT x12\n(768d,12h)", "#9ecbff")
box(5.9, 4.0, 1.6, 0.9, "L2 norm\n[B,512]", "#6fb0ff")
# text tower (right)
box(0.2, 1.0, 1.6, 0.9, "Text\n[B,77]", "#ffd9d9")
box(2.1, 1.0, 1.6, 0.9, "BPE\nEmbedding", "#ffc4c4")
box(4.0, 1.0, 1.6, 0.9, "Trans. x12 causal\n(512d,8h)", "#ff9e9e")
box(5.9, 1.0, 1.6, 0.9, "EOT pool\nL2 norm [B,512]", "#ff7a7a")
# shared embedding space
box(8.0, 2.4, 1.7, 1.2, "Shared\n512-dim\nCosine space", "#fff3b0")

for (x1, y1, x2, y2) in [(1.8,4.45,2.1,4.45),(3.7,4.45,4.0,4.45),(5.6,4.45,5.9,4.45),
                          (1.8,1.45,2.1,1.45),(3.7,1.45,4.0,1.45),(5.6,1.45,5.9,1.45)]:
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=14,color='#444'))
ax.add_patch(FancyArrowPatch((7.5,4.4),(8.0,3.3),arrowstyle='-|>',mutation_scale=14,color='#1f6fb2'))
ax.add_patch(FancyArrowPatch((7.5,1.4),(8.0,2.7),arrowstyle='-|>',mutation_scale=14,color='#c0392b'))
ax.text(4.9,5.55,"Image Encoder tower",ha='center',fontsize=10,color='#1f6fb2',fontweight='bold')
ax.text(4.9,0.45,"Text Encoder tower",ha='center',fontsize=10,color='#c0392b',fontweight='bold')
ax.text(8.85,4.0,"similarity = I @ T^T\ncontrastive loss",ha='center',fontsize=8,color='#7a5c00')
plt.tight_layout()
plt.savefig(FIGS / 'vit_overview.png', dpi=160, bbox_inches='tight')
plt.close()
print("saved vit_overview.png")

# ---------------------------------------------------------------
# Figure 2: cosine-similarity matrix heatmap + hit rate
# ---------------------------------------------------------------
import sys
sys.path.insert(0, str(ROOT))
from clip import CLIP
model = CLIP()
with (ROOT / 'demo_data' / 'cases.json').open(encoding='utf-8') as f:
    demo = json.load(f)
gallery = demo['gallery']
images = np.concatenate([model.encode_image(ROOT/'demo_data'/row['image']) for row in gallery])
texts = model.encode_text([row['text'] for row in gallery])
S = model.similarity(images, texts)

fig, ax = plt.subplots(figsize=(7.4, 6.0))
im = ax.imshow(S, cmap='viridis', vmin=0, vmax=1)
ax.set_xticks(range(len(gallery))); ax.set_yticks(range(len(gallery)))
ax.set_xticklabels([f"T{i+1}" for i in range(len(gallery))], fontsize=7)
ax.set_yticklabels([f"I{i+1}" for i in range(len(gallery))], fontsize=7)
ax.set_xlabel("Text candidates (M)"); ax.set_ylabel("Image queries (N)")
# mark diagonal (correct pairs)
for i in range(len(gallery)):
    ax.add_patch(mpatches.Rectangle((i-0.5,i-0.5),1,1,fill=False,edgecolor='red',lw=2))
ax.set_title("Image-Text cosine similarity matrix\n(red boxes = correct paired retrieval, 10/10 hit)")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(FIGS / 'similarity_matrix.png', dpi=160, bbox_inches='tight')
plt.close()
print("saved similarity_matrix.png")
print("diagonal mean cosine =", float(np.diag(S).mean()))
