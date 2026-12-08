import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# Create figure and axis
fig, ax = plt.subplots(1, 1, figsize=(12, 10))
ax.set_xlim(-6, 6)
ax.set_ylim(-2, 6)
ax.set_aspect('equal')
ax.axis('off')

# Define colors
blue_color = '#E3F2FD'
green_color = '#E8F5E8'
red_color = '#FFEBEE'
gray_color = '#F5F5F5'
border_color = '#333333'

# Function to create rounded rectangle
def create_rounded_rect(x, y, width, height, facecolor, edgecolor, linewidth=2):
    bbox = FancyBboxPatch((x - width/2, y - height/2), width, height,
                          boxstyle="round,pad=0.1", 
                          facecolor=facecolor, 
                          edgecolor=edgecolor,
                          linewidth=linewidth)
    ax.add_patch(bbox)
    return bbox

# Function to create small box
def create_small_box(x, y, width, height, text, facecolor='white'):
    bbox = FancyBboxPatch((x - width/2, y - height/2), width, height,
                          boxstyle="round,pad=0.05", 
                          facecolor=facecolor, 
                          edgecolor=border_color,
                          linewidth=1.5)
    ax.add_patch(bbox)
    ax.text(x, y, text, ha='center', va='center', fontsize=10, fontweight='bold')
    return bbox

# Command & Control Layer (Top)
create_rounded_rect(0, 5, 10, 1.2, blue_color, border_color)
ax.text(0, 5, 'Command & Control Layer', ha='center', va='center', fontsize=12, fontweight='bold')

# C2 Components
create_small_box(-3.5, 5, 2.5, 0.8, 'Palantir Foundry')
create_small_box(0, 5, 2.5, 0.8, 'C2 Dashboard')
create_small_box(3.5, 5, 2.5, 0.8, 'Alert System')

# Processing Layer (Middle)
create_rounded_rect(0, 3, 10, 1.2, green_color, border_color)
ax.text(0, 3, 'Processing Layer', ha='center', va='center', fontsize=12, fontweight='bold')

# Processing Components
create_small_box(-3.5, 3, 2.5, 0.8, 'Scene Restoration')
create_small_box(0, 3, 2.5, 0.8, 'Object Detection')
create_small_box(3.5, 3, 2.5, 0.8, 'Threat Assessment')

# Network Layer (Bottom)
create_rounded_rect(0, 1, 10, 1.2, red_color, border_color)
ax.text(0, 1, 'Network Layer', ha='center', va='center', fontsize=12, fontweight='bold')

# Network Components
create_small_box(-3.5, 1, 2.5, 0.8, '6G Emulation')
create_small_box(0, 1, 2.5, 0.8, 'Data Streaming')
create_small_box(3.5, 1, 2.5, 0.8, 'Security Protocols')

# Draw arrows
def draw_arrow(x1, y1, x2, y2, style='->', color='black', linewidth=2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=linewidth))

# Horizontal connections in Processing Layer
draw_arrow(-3.5, 3, -1, 3, color='green', linewidth=2)
draw_arrow(-1, 3, 1, 3, color='green', linewidth=2)
draw_arrow(1, 3, 3.5, 3, color='green', linewidth=2)

# Vertical connections
draw_arrow(3.5, 3, 0, 5, color='blue', linewidth=2)  # Threat to C2 Dashboard
draw_arrow(0, 1, -3.5, 3, color='red', linewidth=2)  # 6G to Scene Restoration
draw_arrow(0, 1, 0, 3, color='red', linewidth=2)    # Data Streaming to Object Detection

# Add title
ax.text(0, 5.8, 'SPECTRUM System Architecture', ha='center', va='center', 
        fontsize=16, fontweight='bold', color='#333333')

# Add subtitle
ax.text(0, -1.5, 'Three-layer design with integrated components for real-time military threat detection', 
        ha='center', va='center', fontsize=10, style='italic', color='#666666')

# Add layer labels on the right
ax.text(5.5, 5, 'User Interface\n& Command', ha='center', va='center', 
        fontsize=9, color='blue', bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
ax.text(5.5, 3, 'AI Processing\n& Analysis', ha='center', va='center', 
        fontsize=9, color='green', bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
ax.text(5.5, 1, 'Network\n& Security', ha='center', va='center', 
        fontsize=9, color='red', bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

# Add performance metrics
metrics_text = "Performance Metrics:\n93.4 FPS | 85.0% Precision\n15.0ms Latency | 81.1% Confidence"
ax.text(-5.5, 0, metrics_text, ha='center', va='center', 
        fontsize=8, color='#333333', bbox=dict(boxstyle="round,pad=0.3", facecolor='#FFF9C4', alpha=0.9))

plt.tight_layout()
plt.savefig('/Users/giuliovigano/Desktop/1-Giulio/Conference/NEW/1 copy/SPECTRUM_Architecture.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print("PNG image generated: SPECTRUM_Architecture.png")
