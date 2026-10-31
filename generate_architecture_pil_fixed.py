from PIL import Image, ImageDraw, ImageFont

# Create image
width, height = 1200, 800
img = Image.new('RGB', (width, height), 'white')
draw = ImageDraw.Draw(img)

# Define colors
blue_color = '#1976D2'
green_color = '#388E3C'
red_color = '#D32F2F'
gray_color = '#757575'
light_blue = '#E3F2FD'
light_green = '#E8F5E8'
light_red = '#FFEBEE'

# Function to draw rounded rectangle
def draw_rounded_rect(x, y, width, height, fill_color, outline_color, radius=15):
    draw.rounded_rectangle([x, y, x + width, y + height], 
                         radius=radius, fill=fill_color, outline=outline_color, width=2)

# Function to draw text centered
def draw_centered_text(x, y, text, font_size=16, color='black'):
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", font_size)
    except:
        font = ImageFont.load_default()
    
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    draw.text((x - text_width // 2, y - text_height // 2), text, 
             fill=color, font=font)

# Function to draw multiline text
def draw_multiline_text(x, y, text, font_size=12, color='black'):
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", font_size)
    except:
        font = ImageFont.load_default()
    
    lines = text.split('\n')
    line_height = font_size + 2
    
    for i, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        draw.text((x - text_width // 2, y + i * line_height - text_height // 2), line, 
                 fill=color, font=font)

# Command & Control Layer (Top)
draw_rounded_rect(100, 100, 1000, 120, light_blue, blue_color)
draw_centered_text(600, 160, 'Command & Control Layer', font_size=20, color=blue_color)

# C2 Components
draw_rounded_rect(150, 130, 250, 60, 'white', gray_color, radius=10)
draw_centered_text(275, 160, 'Palantir Foundry', font_size=14)

draw_rounded_rect(475, 130, 250, 60, 'white', gray_color, radius=10)
draw_centered_text(600, 160, 'C2 Dashboard', font_size=14)

draw_rounded_rect(800, 130, 250, 60, 'white', gray_color, radius=10)
draw_centered_text(925, 160, 'Alert System', font_size=14)

# Processing Layer (Middle)
draw_rounded_rect(100, 300, 1000, 120, light_green, green_color)
draw_centered_text(600, 360, 'Processing Layer', font_size=20, color=green_color)

# Processing Components
draw_rounded_rect(150, 330, 250, 60, 'white', gray_color, radius=10)
draw_centered_text(275, 360, 'Scene Restoration', font_size=14)

draw_rounded_rect(475, 330, 250, 60, 'white', gray_color, radius=10)
draw_centered_text(600, 360, 'Object Detection', font_size=14)

draw_rounded_rect(800, 330, 250, 60, 'white', gray_color, radius=10)
draw_centered_text(925, 360, 'Threat Assessment', font_size=14)

# Network Layer (Bottom)
draw_rounded_rect(100, 500, 1000, 120, light_red, red_color)
draw_centered_text(600, 560, 'Network Layer', font_size=20, color=red_color)

# Network Components
draw_rounded_rect(150, 530, 250, 60, 'white', gray_color, radius=10)
draw_centered_text(275, 560, '6G Emulation', font_size=14)

draw_rounded_rect(475, 530, 250, 60, 'white', gray_color, radius=10)
draw_centered_text(600, 560, 'Data Streaming', font_size=14)

draw_rounded_rect(800, 530, 250, 60, 'white', gray_color, radius=10)
draw_centered_text(925, 560, 'Security Protocols', font_size=14)

# Draw arrows (connections)
def draw_arrow(x1, y1, x2, y2, color='black'):
    draw.line([x1, y1, x2, y2], fill=color, width=3)
    # Arrowhead
    angle = math.atan2(y2 - y1, x2 - x1)
    arrow_length = 15
    arrow_angle = math.pi / 6
    
    x3 = x2 - arrow_length * math.cos(angle - arrow_angle)
    y3 = y2 - arrow_length * math.sin(angle - arrow_angle)
    x4 = x2 - arrow_length * math.cos(angle + arrow_angle)
    y4 = y2 - arrow_length * math.sin(angle + arrow_angle)
    
    draw.polygon([(x2, y2), (x3, y3), (x4, y4)], fill=color)

import math

# Horizontal connections in Processing Layer
draw_arrow(400, 360, 475, 360, green_color)
draw_arrow(725, 360, 800, 360, green_color)

# Vertical connections
draw_arrow(925, 330, 600, 190, blue_color)  # Threat to C2 Dashboard
draw_arrow(275, 500, 275, 390, red_color)  # 6G to Scene Restoration
draw_arrow(600, 500, 600, 390, red_color)  # Data Streaming to Object Detection

# Title
draw_centered_text(600, 50, 'SPECTRUM System Architecture', font_size=24, color='black')

# Subtitle
draw_multiline_text(600, 750, 'Three-layer design with integrated components', 
                     font_size=12, color='gray')

# Performance metrics
metrics_text = "Performance Metrics:\n93.4 FPS | 85.0% Precision\n15.0ms Latency | 81.1% Confidence"
draw_multiline_text(100, 700, metrics_text, font_size=10, color='black')

# Layer labels
draw_multiline_text(1100, 160, 'User Interface\n& Command', font_size=11, color=blue_color)
draw_multiline_text(1100, 360, 'AI Processing\n& Analysis', font_size=11, color=green_color)
draw_multiline_text(1100, 560, 'Network\n& Security', font_size=11, color=red_color)

# Save image
img.save('/Users/giuliovigano/Desktop/1-Giulio/Conference/NEW/1 copy/SPECTRUM_Architecture.png', 'PNG')
print("PNG image generated successfully: SPECTRUM_Architecture.png")
