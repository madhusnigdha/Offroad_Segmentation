"""
Vehicle Navigation UI - Desert Terrain Visualization
A FalconEditor-style interface for visualizing navigable routes in offroad terrain.

Navigation Color Coding:
- GREEN: Navigable routes (Landscape, Dry Grass, Ground Clutter)
- BLUE: Non-navigable obstacles (Trees, Rocks, Logs, Sky)
- RED: Risky paths (Lush Bushes, Dry Bushes)
"""

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
import os
import glob

# ============================================================================
# Configuration
# ============================================================================

# Paths
TEST_IMAGES_DIR = "Offroad_Segmentation_testImages/Offroad_Segmentation_testImages/Color_Images"
SEGMENTATION_DIR = "Offroad_Segmentation_testImages/Offroad_Segmentation_testImages/Segmentation"

# Mapping from raw pixel values to class IDs
value_map = {
    0: 0,        # Background
    100: 1,      # Trees
    200: 2,      # Lush Bushes
    300: 3,      # Dry Grass
    500: 4,      # Dry Bushes
    550: 5,      # Ground Clutter
    700: 6,      # Logs
    800: 7,      # Rocks
    7100: 8,     # Landscape
    10000: 9     # Sky
}

# Class names
class_names = [
    'Background', 'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes',
    'Ground Clutter', 'Logs', 'Rocks', 'Landscape', 'Sky'
]

# Navigation classification
# GREEN (Navigable): Landscape, Dry Grass, Ground Clutter
# BLUE (Non-navigable): Trees, Rocks, Logs, Sky, Background
# RED (Risky): Lush Bushes, Dry Bushes

NAVIGABLE_CLASSES = [3, 5, 8]      # Dry Grass, Ground Clutter, Landscape
RISKY_CLASSES = [2, 4]              # Lush Bushes, Dry Bushes
NON_NAVIGABLE_CLASSES = [0, 1, 6, 7, 9]  # Background, Trees, Logs, Rocks, Sky

# Navigation color palette (BGR for cv2, RGB for display)
NAV_COLORS = {
    'navigable': (0, 255, 0),       # Green
    'risky': (255, 0, 0),           # Red
    'non_navigable': (0, 100, 255), # Blue
}

n_classes = 10

# ============================================================================
# Helper Functions
# ============================================================================

def convert_mask(mask):
    """Convert raw mask values to class IDs."""
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw_value, new_value in value_map.items():
        new_arr[arr == raw_value] = new_value
    return new_arr


def create_navigation_overlay(mask):
    """Convert segmentation mask to navigation color overlay."""
    h, w = mask.shape
    nav_overlay = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Apply navigation colors
    for class_id in NAVIGABLE_CLASSES:
        nav_overlay[mask == class_id] = NAV_COLORS['navigable']
    
    for class_id in RISKY_CLASSES:
        nav_overlay[mask == class_id] = NAV_COLORS['risky']
    
    for class_id in NON_NAVIGABLE_CLASSES:
        nav_overlay[mask == class_id] = NAV_COLORS['non_navigable']
    
    return nav_overlay


def draw_vehicle(image, position, size=60, rotation=0):
    """Draw a vehicle icon on the image."""
    img = image.copy()
    cx, cy = position
    
    # Create vehicle shape (simplified top-down view)
    # Main body
    body_pts = np.array([
        [cx - size//3, cy - size//2],
        [cx + size//3, cy - size//2],
        [cx + size//3, cy + size//2],
        [cx - size//3, cy + size//2]
    ], np.int32)
    
    # Rotate points
    if rotation != 0:
        angle_rad = np.radians(rotation)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        center = np.array([cx, cy])
        rotated_pts = []
        for pt in body_pts:
            pt_centered = pt - center
            rotated = np.array([
                pt_centered[0] * cos_a - pt_centered[1] * sin_a,
                pt_centered[0] * sin_a + pt_centered[1] * cos_a
            ])
            rotated_pts.append((rotated + center).astype(int))
        body_pts = np.array(rotated_pts)
    
    # Draw vehicle body
    cv2.fillPoly(img, [body_pts], (255, 165, 0))  # Orange body
    cv2.polylines(img, [body_pts], True, (0, 0, 0), 2)  # Black outline
    
    # Draw direction indicator (front of vehicle)
    front_x = int(cx + (size//2 + 10) * np.sin(np.radians(rotation)))
    front_y = int(cy - (size//2 + 10) * np.cos(np.radians(rotation)))
    cv2.arrowedLine(img, (cx, cy), (front_x, front_y), (255, 255, 255), 3, tipLength=0.5)
    
    return img


def blend_overlay(original, overlay, alpha=0.5):
    """Blend navigation overlay with original image."""
    return cv2.addWeighted(original, 1 - alpha, overlay, alpha, 0)


def get_navigation_stats(mask):
    """Calculate navigation statistics from mask."""
    total_pixels = mask.size
    
    navigable = sum(np.sum(mask == c) for c in NAVIGABLE_CLASSES)
    risky = sum(np.sum(mask == c) for c in RISKY_CLASSES)
    non_navigable = sum(np.sum(mask == c) for c in NON_NAVIGABLE_CLASSES)
    
    stats = {
        'navigable': (navigable / total_pixels) * 100,
        'risky': (risky / total_pixels) * 100,
        'non_navigable': (non_navigable / total_pixels) * 100
    }
    return stats


def get_terrain_info_at_point(mask, x, y):
    """Get terrain class at specific point."""
    if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]:
        class_id = mask[y, x]
        class_name = class_names[class_id]
        if class_id in NAVIGABLE_CLASSES:
            nav_status = "✅ NAVIGABLE"
        elif class_id in RISKY_CLASSES:
            nav_status = "⚠️ RISKY"
        else:
            nav_status = "❌ NON-NAVIGABLE"
        return f"{class_name} - {nav_status}"
    return "Out of bounds"


# ============================================================================
# Image Processing
# ============================================================================

class TerrainAnalyzer:
    def __init__(self):
        self.image_files = []
        self.current_idx = 0
        self.current_mask = None
        self.vehicle_pos = (0, 0)
        self.vehicle_rotation = 0
        self.load_images()
    
    def load_images(self):
        """Load available image files."""
        if os.path.exists(TEST_IMAGES_DIR):
            self.image_files = sorted(glob.glob(os.path.join(TEST_IMAGES_DIR, "*.png")))
        if not self.image_files:
            print("Warning: No test images found. Using placeholder.")
            self.image_files = []
    
    def get_current_image(self):
        """Get current image and segmentation mask."""
        if not self.image_files:
            # Create placeholder
            img = np.ones((480, 640, 3), dtype=np.uint8) * 128
            mask = np.zeros((480, 640), dtype=np.uint8)
            return img, mask
        
        img_path = self.image_files[self.current_idx]
        img_name = os.path.basename(img_path)
        mask_path = os.path.join(SEGMENTATION_DIR, img_name)
        
        # Load image
        img = np.array(Image.open(img_path).convert('RGB'))
        
        # Load and convert mask
        if os.path.exists(mask_path):
            mask = np.array(Image.open(mask_path))
            mask = convert_mask(mask)
        else:
            # If no mask, assume all navigable
            mask = np.ones((img.shape[0], img.shape[1]), dtype=np.uint8) * 8
        
        self.current_mask = mask
        return img, mask
    
    def process_image(self, overlay_alpha, show_vehicle, vehicle_x, vehicle_y, vehicle_rot):
        """Process image with navigation overlay and vehicle."""
        img, mask = self.get_current_image()
        
        # Create navigation overlay
        nav_overlay = create_navigation_overlay(mask)
        
        # Blend with original
        result = blend_overlay(img, nav_overlay, overlay_alpha)
        
        # Add vehicle if enabled
        if show_vehicle:
            vx = int(vehicle_x * img.shape[1] / 100)
            vy = int(vehicle_y * img.shape[0] / 100)
            result = draw_vehicle(result, (vx, vy), size=50, rotation=vehicle_rot)
            self.vehicle_pos = (vx, vy)
            self.vehicle_rotation = vehicle_rot
        
        # Get stats
        stats = get_navigation_stats(mask)
        
        return result, stats
    
    def next_image(self):
        """Go to next image."""
        if self.image_files:
            self.current_idx = (self.current_idx + 1) % len(self.image_files)
        return self.current_idx
    
    def prev_image(self):
        """Go to previous image."""
        if self.image_files:
            self.current_idx = (self.current_idx - 1) % len(self.image_files)
        return self.current_idx
    
    def get_image_info(self):
        """Get current image info."""
        if not self.image_files:
            return "No images loaded"
        return f"Image {self.current_idx + 1}/{len(self.image_files)}: {os.path.basename(self.image_files[self.current_idx])}"


# Global analyzer instance
analyzer = TerrainAnalyzer()


# ============================================================================
# Gradio Interface Functions
# ============================================================================

def update_visualization(overlay_alpha, show_vehicle, vehicle_x, vehicle_y, vehicle_rot):
    """Update the visualization based on controls."""
    result, stats = analyzer.process_image(
        overlay_alpha, show_vehicle, vehicle_x, vehicle_y, vehicle_rot
    )
    
    # Format stats
    stats_text = f"""
### 📊 Navigation Analysis

| Zone Type | Coverage |
|-----------|----------|
| 🟢 Navigable | {stats['navigable']:.1f}% |
| 🔴 Risky | {stats['risky']:.1f}% |
| 🔵 Non-Navigable | {stats['non_navigable']:.1f}% |

**Current Image:** {analyzer.get_image_info()}
"""
    
    # Get terrain at vehicle position
    if show_vehicle and analyzer.current_mask is not None:
        terrain = get_terrain_info_at_point(
            analyzer.current_mask, 
            int(vehicle_x * analyzer.current_mask.shape[1] / 100),
            int(vehicle_y * analyzer.current_mask.shape[0] / 100)
        )
        stats_text += f"\n**Vehicle Position Terrain:** {terrain}"
    
    return result, stats_text


def go_next():
    """Navigate to next image."""
    analyzer.next_image()
    return analyzer.get_image_info()


def go_prev():
    """Navigate to previous image."""
    analyzer.prev_image()
    return analyzer.get_image_info()


def create_legend_image():
    """Create a legend image showing color codes."""
    legend = np.ones((100, 400, 3), dtype=np.uint8) * 255
    
    # Draw color boxes and labels
    cv2.rectangle(legend, (10, 10), (50, 40), NAV_COLORS['navigable'], -1)
    cv2.rectangle(legend, (10, 10), (50, 40), (0, 0, 0), 1)
    cv2.putText(legend, "Navigable", (60, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    cv2.rectangle(legend, (160, 10), (200, 40), NAV_COLORS['risky'], -1)
    cv2.rectangle(legend, (160, 10), (200, 40), (0, 0, 0), 1)
    cv2.putText(legend, "Risky", (210, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    cv2.rectangle(legend, (280, 10), (320, 40), NAV_COLORS['non_navigable'], -1)
    cv2.rectangle(legend, (280, 10), (320, 40), (0, 0, 0), 1)
    cv2.putText(legend, "Non-Navigable", (330, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    
    # Vehicle legend
    cv2.rectangle(legend, (10, 55), (50, 85), (255, 165, 0), -1)
    cv2.rectangle(legend, (10, 55), (50, 85), (0, 0, 0), 1)
    cv2.putText(legend, "Vehicle", (60, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    return legend


# ============================================================================
# Main UI
# ============================================================================

def create_ui():
    """Create the Gradio interface."""
    
    custom_css = """
    .gradio-container {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .main-title {
        text-align: center;
        color: #2c3e50;
        margin-bottom: 20px;
    }
    .panel {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
    }
    """
    
    with gr.Blocks(css=custom_css, title="Desert Terrain Navigation Analyzer", theme=gr.themes.Soft()) as demo:
        
        # Header
        gr.Markdown("""
        # 🚗 Desert Terrain Navigation Analyzer
        ### FalconEditor-Style Vehicle Navigation Visualization
        
        **Color Legend:**
        - 🟢 **Green**: Navigable routes (Landscape, Dry Grass, Ground Clutter)
        - 🔴 **Red**: Risky paths (Lush Bushes, Dry Bushes)
        - 🔵 **Blue**: Non-navigable obstacles (Trees, Rocks, Logs, Sky)
        """)
        
        with gr.Row():
            # Main visualization panel
            with gr.Column(scale=3):
                output_image = gr.Image(
                    label="Navigation Visualization",
                    type="numpy",
                    height=500
                )
                
                with gr.Row():
                    prev_btn = gr.Button("⬅️ Previous", size="sm")
                    image_info = gr.Textbox(
                        value=analyzer.get_image_info(),
                        label="Current Image",
                        interactive=False
                    )
                    next_btn = gr.Button("Next ➡️", size="sm")
            
            # Control panel
            with gr.Column(scale=1):
                gr.Markdown("### 🎛️ Controls")
                
                overlay_alpha = gr.Slider(
                    minimum=0.1, maximum=0.9, value=0.4, step=0.05,
                    label="Overlay Transparency"
                )
                
                gr.Markdown("---")
                gr.Markdown("### 🚙 Vehicle Settings")
                
                show_vehicle = gr.Checkbox(
                    value=True,
                    label="Show Vehicle"
                )
                
                vehicle_x = gr.Slider(
                    minimum=0, maximum=100, value=50, step=1,
                    label="Vehicle X Position (%)"
                )
                
                vehicle_y = gr.Slider(
                    minimum=0, maximum=100, value=70, step=1,
                    label="Vehicle Y Position (%)"
                )
                
                vehicle_rot = gr.Slider(
                    minimum=0, maximum=360, value=0, step=5,
                    label="Vehicle Rotation (°)"
                )
                
                gr.Markdown("---")
                
                stats_output = gr.Markdown(
                    value="Click 'Analyze Terrain' to see statistics"
                )
                
                analyze_btn = gr.Button("🔍 Analyze Terrain", variant="primary")
        
        # Legend image
        with gr.Row():
            legend_img = gr.Image(
                value=create_legend_image(),
                label="Navigation Legend",
                height=120
            )
        
        # Event handlers
        def refresh_view(*args):
            img, stats = update_visualization(*args)
            return img, stats
        
        # Connect controls to update function
        inputs = [overlay_alpha, show_vehicle, vehicle_x, vehicle_y, vehicle_rot]
        outputs = [output_image, stats_output]
        
        analyze_btn.click(fn=refresh_view, inputs=inputs, outputs=outputs)
        
        # Auto-update on slider changes
        for control in [overlay_alpha, vehicle_x, vehicle_y, vehicle_rot]:
            control.change(fn=refresh_view, inputs=inputs, outputs=outputs)
        
        show_vehicle.change(fn=refresh_view, inputs=inputs, outputs=outputs)
        
        # Navigation buttons
        def nav_next(*args):
            go_next()
            img, stats = update_visualization(*args)
            return img, stats, analyzer.get_image_info()
        
        def nav_prev(*args):
            go_prev()
            img, stats = update_visualization(*args)
            return img, stats, analyzer.get_image_info()
        
        next_btn.click(
            fn=nav_next,
            inputs=inputs,
            outputs=[output_image, stats_output, image_info]
        )
        
        prev_btn.click(
            fn=nav_prev,
            inputs=inputs,
            outputs=[output_image, stats_output, image_info]
        )
        
        # Initial load
        demo.load(fn=refresh_view, inputs=inputs, outputs=outputs)
        
        gr.Markdown("""
        ---
        ### 📋 Instructions
        1. Use the **Previous/Next** buttons to navigate through terrain images
        2. Adjust **Overlay Transparency** to see more/less of the original terrain
        3. Enable **Show Vehicle** to place a vehicle on the terrain
        4. Move the vehicle using **X/Y Position** sliders
        5. Rotate the vehicle with the **Rotation** slider
        6. Check the **Navigation Analysis** panel for terrain statistics
        
        ### 🔬 Terrain Classes
        - **Navigable**: Landscape, Dry Grass, Ground Clutter (safe for vehicle)
        - **Risky**: Lush Bushes, Dry Bushes (proceed with caution)
        - **Non-Navigable**: Trees, Rocks, Logs, Sky (obstacles/impassable)
        """)
    
    return demo


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("🚗 Desert Terrain Navigation Analyzer")
    print("=" * 60)
    print(f"Loading images from: {TEST_IMAGES_DIR}")
    print(f"Found {len(analyzer.image_files)} terrain images")
    print("-" * 60)
    
    demo = create_ui()
    demo.launch(
        share=False,
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True
    )
