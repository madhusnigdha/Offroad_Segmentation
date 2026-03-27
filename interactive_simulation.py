"""
Interactive Navigation Simulation
Real-time segmentation visualization in browser using Gradio
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import cv2
import os
from glob import glob
import gradio as gr
import heapq

# ============================================================================
# Model Architecture
# ============================================================================

class SegmentationHeadConvNeXt(nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=7, padding=3),
            nn.GELU()
        )

        self.block = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=7, padding=3, groups=128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=1),
            nn.GELU(),
        )

        self.classifier = nn.Conv2d(128, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block(x)
        return self.classifier(x)


# ============================================================================
# Configuration
# ============================================================================

CLASS_NAMES = [
    'Background', 'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes',
    'Ground Clutter', 'Logs', 'Rocks', 'Landscape', 'Sky'
]

# Navigation classification
NAVIGABLE_CLASSES = {3, 5, 8}      # Green - Can drive safely
RISKY_CLASSES = {2, 4}             # Red - Proceed with caution
NON_NAVIGABLE_CLASSES = {0, 1, 6, 7, 9}  # Blue - Cannot drive

# Colors (RGB for PIL)
COLOR_NAVIGABLE = (0, 255, 0)      # Green
COLOR_RISKY = (255, 0, 0)          # Red
COLOR_NON_NAVIGABLE = (0, 0, 255)  # Blue

# Segmentation colors per class
CLASS_COLORS = [
    (0, 0, 0),        # Background - black
    (34, 139, 34),    # Trees - forest green
    (0, 255, 0),      # Lush Bushes - lime
    (210, 180, 140),  # Dry Grass - tan
    (139, 90, 43),    # Dry Bushes - brown
    (128, 128, 0),    # Ground Clutter - olive
    (139, 69, 19),    # Logs - saddle brown
    (128, 128, 128),  # Rocks - gray
    (160, 82, 45),    # Landscape - sienna
    (135, 206, 235),  # Sky - sky blue
]

# Image dimensions
W = int(((960 / 2) // 14) * 14)  # 476
H = int(((540 / 2) // 14) * 14)  # 266


# ============================================================================
# Global Model Loading
# ============================================================================

print("Loading models...")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, 'Offroad_Segmentation_Scripts', 'segmentation_head.pth')
TEST_IMAGES_DIR = os.path.join(SCRIPT_DIR, 'Offroad_Segmentation_testImages', 'Offroad_Segmentation_testImages', 'Color_Images')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# Load backbone
print("Loading DINOv2 backbone...")
BACKBONE = torch.hub.load(repo_or_dir="facebookresearch/dinov2", model="dinov2_vits14")
BACKBONE.eval()
BACKBONE.to(DEVICE)

# Load classifier
print("Loading segmentation head...")
CLASSIFIER = SegmentationHeadConvNeXt(
    in_channels=384,
    out_channels=10,
    tokenW=W // 14,
    tokenH=H // 14
)
CLASSIFIER.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
CLASSIFIER.to(DEVICE)
CLASSIFIER.eval()

# Transform
TRANSFORM = transforms.Compose([
    transforms.Resize((H, W)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Get test images
IMAGE_PATHS = sorted(glob(os.path.join(TEST_IMAGES_DIR, '*.png')))
if not IMAGE_PATHS:
    IMAGE_PATHS = sorted(glob(os.path.join(TEST_IMAGES_DIR, '*.jpg')))
print(f"Found {len(IMAGE_PATHS)} test images")


# ============================================================================
# Inference Functions
# ============================================================================

def predict_segmentation(image):
    """Run inference and return predicted mask."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image).convert("RGB")
    
    img_tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        features = BACKBONE.forward_features(img_tensor)["x_norm_patchtokens"]
        logits = CLASSIFIER(features)
        outputs = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        mask = torch.argmax(outputs, dim=1).squeeze(0).cpu().numpy()
    
    return mask


def create_class_visualization(mask):
    """Create colored segmentation mask showing all classes."""
    h, w = mask.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    
    for class_id in range(10):
        colored[mask == class_id] = CLASS_COLORS[class_id]
    
    return colored


def create_navigation_overlay(mask):
    """Create navigation overlay (green/red/blue) with enhanced visuals."""
    h, w = mask.shape
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Create depth gradient (darker at top, brighter at bottom)
    depth_gradient = np.linspace(0.6, 1.0, h).reshape(-1, 1, 1)
    
    # Fill base colors
    for class_id in range(10):
        if class_id in NAVIGABLE_CLASSES:
            overlay[mask == class_id] = COLOR_NAVIGABLE
        elif class_id in RISKY_CLASSES:
            overlay[mask == class_id] = COLOR_RISKY
        else:
            overlay[mask == class_id] = COLOR_NON_NAVIGABLE
    
    # Apply depth gradient
    overlay = (overlay.astype(np.float32) * depth_gradient).astype(np.uint8)
    
    # Add subtle grid overlay for tech look
    grid_spacing = 20
    grid_color = (50, 50, 50)
    for x in range(0, w, grid_spacing):
        cv2.line(overlay, (x, 0), (x, h), grid_color, 1)
    for y in range(0, h, grid_spacing):
        cv2.line(overlay, (0, y), (w, y), grid_color, 1)
    
    # Add vignette effect using numpy
    center_x, center_y = w // 2, h // 2
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
    max_dist = np.sqrt(center_x**2 + center_y**2)
    vignette = 1.0 - 0.25 * (dist / max_dist)
    vignette = vignette[:, :, np.newaxis]
    
    overlay = (overlay.astype(np.float32) * vignette).astype(np.uint8)
    
    return overlay


def apply_desert_transform(image):
    """Transform to desert-like appearance."""
    img = np.array(image)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = hsv[:, :, 1] * 0.65
    hsv[:, :, 0] = np.clip(hsv[:, :, 0] + 10, 0, 179)
    hsv = hsv.astype(np.uint8)
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    result = result.astype(np.float32)
    result[:, :, 0] = np.clip(result[:, :, 0] * 1.1, 0, 255)
    result[:, :, 1] = result[:, :, 1] * 0.95
    result[:, :, 2] = result[:, :, 2] * 0.85
    return result.astype(np.uint8)


def blend_images(original, overlay, alpha=0.4):
    """Blend original with overlay."""
    return cv2.addWeighted(original, 1 - alpha, overlay, alpha, 0)


def get_class_percentages(mask):
    """Calculate percentage of each class in the mask."""
    total_pixels = mask.size
    percentages = {}
    for i, name in enumerate(CLASS_NAMES):
        count = np.sum(mask == i)
        pct = (count / total_pixels) * 100
        if pct > 0.1:  # Only show classes with >0.1%
            percentages[name] = pct
    return percentages


def get_navigation_stats(mask):
    """Get navigation statistics."""
    total = mask.size
    navigable = sum(np.sum(mask == c) for c in NAVIGABLE_CLASSES)
    risky = sum(np.sum(mask == c) for c in RISKY_CLASSES)
    blocked = sum(np.sum(mask == c) for c in NON_NAVIGABLE_CLASSES)
    
    return {
        "Navigable": (navigable / total) * 100,
        "Caution": (risky / total) * 100,
        "Blocked": (blocked / total) * 100
    }


# ============================================================================
# Pathfinding Functions
# ============================================================================

def create_cost_map(mask):
    """Create cost map for pathfinding based on terrain."""
    h, w = mask.shape
    cost_map = np.ones((h, w), dtype=np.float32) * 1000  # High cost by default
    
    for class_id in range(10):
        if class_id in NAVIGABLE_CLASSES:
            cost_map[mask == class_id] = 1  # Low cost - easy to traverse
        elif class_id in RISKY_CLASSES:
            cost_map[mask == class_id] = 10  # Medium cost - possible but risky
        else:
            cost_map[mask == class_id] = 1000  # Very high cost - avoid
    
    return cost_map


def astar_pathfinding(cost_map, start, goal):
    """A* pathfinding algorithm to find optimal path."""
    h, w = cost_map.shape
    
    # Priority queue: (f_score, counter, position)
    open_set = []
    counter = 0
    heapq.heappush(open_set, (0, counter, start))
    
    came_from = {}
    g_score = {start: 0}
    f_score = {start: heuristic(start, goal)}
    
    visited = set()
    
    # 8-directional movement
    directions = [
        (-1, 0), (1, 0), (0, -1), (0, 1),  # Cardinal
        (-1, -1), (-1, 1), (1, -1), (1, 1)  # Diagonal
    ]
    
    while open_set:
        _, _, current = heapq.heappop(open_set)
        
        if current in visited:
            continue
        visited.add(current)
        
        # Reached goal (or close enough - within 5 pixels of top)
        if current[0] <= 5:
            return reconstruct_path(came_from, current)
        
        for dy, dx in directions:
            ny, nx = current[0] + dy, current[1] + dx
            
            if 0 <= ny < h and 0 <= nx < w:
                neighbor = (ny, nx)
                
                if neighbor in visited:
                    continue
                
                # Cost includes terrain cost and distance
                move_cost = 1.414 if (dy != 0 and dx != 0) else 1.0
                tentative_g = g_score[current] + cost_map[ny, nx] * move_cost
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + heuristic(neighbor, goal)
                    f_score[neighbor] = f
                    counter += 1
                    heapq.heappush(open_set, (f, counter, neighbor))
    
    return None  # No path found


def heuristic(a, b):
    """Euclidean distance heuristic."""
    return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)


def reconstruct_path(came_from, current):
    """Reconstruct path from came_from dict."""
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    return path[::-1]


def find_optimal_path(mask):
    """Find optimal path from bottom to top of image."""
    h, w = mask.shape
    cost_map = create_cost_map(mask)
    
    # Start from bottom center
    start = (h - 1, w // 2)
    
    # Goal is top center
    goal = (0, w // 2)
    
    # Find best starting point at bottom (most navigable)
    best_start = start
    best_cost = cost_map[start[0], start[1]]
    for x in range(w // 4, 3 * w // 4):
        if cost_map[h - 1, x] < best_cost:
            best_cost = cost_map[h - 1, x]
            best_start = (h - 1, x)
    
    path = astar_pathfinding(cost_map, best_start, goal)
    return path


def draw_path_on_overlay(overlay, path, color=(255, 255, 0), thickness=3):
    """Draw the optimal path on the overlay image with enhanced visuals."""
    if path is None or len(path) < 2:
        return overlay
    
    result = overlay.copy()
    h, w = result.shape[:2]
    
    # Create glow effect layer
    glow_layer = np.zeros_like(result)
    
    # Draw gradient path with color transition (cyan -> yellow -> magenta)
    num_points = len(path)
    for i in range(num_points - 1):
        # Calculate gradient color based on position
        t = i / max(1, num_points - 1)
        
        # Gradient: Cyan (0,255,255) -> Yellow (255,255,0) -> Magenta (255,0,255)
        if t < 0.5:
            t2 = t * 2
            r = int(0 + (255 - 0) * t2)
            g = 255
            b = int(255 + (0 - 255) * t2)
        else:
            t2 = (t - 0.5) * 2
            r = 255
            g = int(255 + (0 - 255) * t2)
            b = int(0 + (255 - 0) * t2)
        
        gradient_color = (r, g, b)
        
        pt1 = (path[i][1], path[i][0])
        pt2 = (path[i+1][1], path[i+1][0])
        
        # Draw glow (thick blurred line)
        cv2.line(glow_layer, pt1, pt2, gradient_color, thickness + 8)
        
        # Draw main path
        cv2.line(result, pt1, pt2, gradient_color, thickness + 2)
        
        # Draw bright core
        cv2.line(result, pt1, pt2, (255, 255, 255), thickness - 1)
    
    # Blur the glow layer and blend
    glow_layer = cv2.GaussianBlur(glow_layer, (15, 15), 0)
    result = cv2.addWeighted(result, 1.0, glow_layer, 0.5, 0)
    
    # Draw waypoint markers along the path
    marker_spacing = max(1, len(path) // 10)
    for i in range(0, len(path), marker_spacing):
        pt = (path[i][1], path[i][0])
        t = i / max(1, len(path) - 1)
        # Small diamond markers
        size = 4
        pts = np.array([
            [pt[0], pt[1] - size],
            [pt[0] + size, pt[1]],
            [pt[0], pt[1] + size],
            [pt[0] - size, pt[1]]
        ], np.int32)
        cv2.fillPoly(result, [pts], (255, 255, 255))
        cv2.polylines(result, [pts], True, (0, 0, 0), 1)
    
    # Draw animated-style start point with pulsing rings effect
    start_pt = (path[0][1], path[0][0])
    # Outer rings (simulating pulse animation)
    cv2.circle(result, start_pt, 18, (0, 255, 255), 2)
    cv2.circle(result, start_pt, 14, (0, 200, 200), 2)
    cv2.circle(result, start_pt, 10, (0, 150, 150), 2)
    # Inner filled circle
    cv2.circle(result, start_pt, 7, (0, 255, 255), -1)
    cv2.circle(result, start_pt, 7, (255, 255, 255), 2)
    # Start label
    cv2.putText(result, "START", (start_pt[0] - 20, start_pt[1] - 22), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2)
    cv2.putText(result, "START", (start_pt[0] - 20, start_pt[1] - 22), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    
    # Draw animated-style end point
    end_pt = (path[-1][1], path[-1][0])
    # Outer rings
    cv2.circle(result, end_pt, 18, (255, 0, 255), 2)
    cv2.circle(result, end_pt, 14, (200, 0, 200), 2)
    cv2.circle(result, end_pt, 10, (150, 0, 150), 2)
    # Inner filled circle
    cv2.circle(result, end_pt, 7, (255, 0, 255), -1)
    cv2.circle(result, end_pt, 7, (255, 255, 255), 2)
    # End label
    cv2.putText(result, "GOAL", (end_pt[0] - 15, end_pt[1] - 22), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2)
    cv2.putText(result, "GOAL", (end_pt[0] - 15, end_pt[1] - 22), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
    
    # Draw direction arrows along path
    arrow_spacing = max(1, len(path) // 5)
    for i in range(arrow_spacing, len(path) - arrow_spacing, arrow_spacing):
        pt1 = np.array([path[i][1], path[i][0]])
        pt2 = np.array([path[i + 1][1], path[i + 1][0]])
        direction = pt2 - pt1
        if np.linalg.norm(direction) > 0:
            direction = direction / np.linalg.norm(direction)
            arrow_pt = tuple(pt1.astype(int))
            arrow_end = tuple((pt1 + direction * 12).astype(int))
            cv2.arrowedLine(result, arrow_pt, arrow_end, (255, 255, 255), 2, tipLength=0.5)
    
    return result


# ============================================================================
# Gradio Interface Functions
# ============================================================================

def process_image(image, overlay_alpha, apply_desert, view_mode, show_path=True):
    """Main processing function for Gradio."""
    if image is None:
        return None, None, "No image provided"
    
    # Convert to PIL if needed
    if isinstance(image, np.ndarray):
        pil_image = Image.fromarray(image).convert("RGB")
    else:
        pil_image = image.convert("RGB")
    
    # Resize
    pil_image = pil_image.resize((W, H))
    img_array = np.array(pil_image)
    
    # Apply desert transform if enabled
    if apply_desert:
        img_array = apply_desert_transform(img_array)
    
    # Run segmentation
    mask = predict_segmentation(pil_image)
    
    # Find optimal path if enabled
    path = None
    path_info = ""
    if show_path:
        path = find_optimal_path(mask)
        if path:
            path_info = f"\n**Optimal Path:** Found ({len(path)} waypoints)\n"
        else:
            path_info = "\n**Optimal Path:** No safe path found!\n"
    
    # Create visualizations based on view mode
    if view_mode == "Navigation Overlay":
        overlay = create_navigation_overlay(mask)
        if show_path and path:
            overlay = draw_path_on_overlay(overlay, path)
        result = blend_images(img_array, overlay, overlay_alpha)
    elif view_mode == "Segmentation Classes":
        overlay = create_class_visualization(mask)
        result = blend_images(img_array, overlay, overlay_alpha)
    elif view_mode == "Navigation Only":
        result = create_navigation_overlay(mask)
        if show_path and path:
            result = draw_path_on_overlay(result, path)
    elif view_mode == "Segmentation Only":
        result = create_class_visualization(mask)
    else:  # Original
        result = img_array
    
    # Create navigation map with path
    nav_map = create_navigation_overlay(mask)
    if show_path and path:
        nav_map = draw_path_on_overlay(nav_map, path)
    
    # Get statistics
    nav_stats = get_navigation_stats(mask)
    class_pcts = get_class_percentages(mask)
    
    stats_text = "**Navigation Summary:**\n"
    stats_text += f"- 🟢 Navigable: {nav_stats['Navigable']:.1f}%\n"
    stats_text += f"- 🔴 Risky: {nav_stats['Caution']:.1f}%\n"
    stats_text += f"- 🔵 Non-navigable: {nav_stats['Blocked']:.1f}%\n"
    stats_text += path_info
    stats_text += "\n**Class Breakdown:**\n"
    for name, pct in sorted(class_pcts.items(), key=lambda x: -x[1]):
        stats_text += f"- {name}: {pct:.1f}%\n"
    
    return result, nav_map, stats_text


def load_test_image(image_index):
    """Load a test image by index."""
    if not IMAGE_PATHS:
        return None
    idx = int(image_index) % len(IMAGE_PATHS)
    img = Image.open(IMAGE_PATHS[idx]).convert("RGB")
    return np.array(img.resize((W, H)))


# ============================================================================
# Build Gradio Interface
# ============================================================================

# Offroad/Desert themed CSS
CUSTOM_CSS = """
/* Desert/Offroad color palette */
:root {
    --desert-sand: #D4A574;
    --burnt-orange: #CC5500;
    --earth-brown: #8B4513;
    --dark-terrain: #2C2416;
    --warm-tan: #C4A77D;
    --dusty-olive: #6B7B3C;
    --rock-gray: #5A5A5A;
    --sunset-gold: #E8A63D;
}

/* Base typography */
* {
    font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, 'Roboto', sans-serif !important;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

/* Main container styling */
.gradio-container {
    background: linear-gradient(135deg, #2C2416 0%, #3D3525 50%, #4A4230 100%) !important;
    font-size: 14px !important;
    line-height: 1.6 !important;
    letter-spacing: 0.01em !important;
}

/* Header styling */
h1 {
    color: #E8A63D !important;
    font-size: 1.75rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
    margin-bottom: 0.5rem !important;
    text-shadow: 1px 1px 2px rgba(0,0,0,0.5);
}

h2, h3 {
    color: #E8A63D !important;
    font-size: 1.1rem !important;
    font-weight: 500 !important;
    letter-spacing: -0.01em !important;
    text-shadow: 1px 1px 2px rgba(0,0,0,0.5);
}

/* Body text */
p, span, div {
    font-size: 0.875rem !important;
    line-height: 1.5 !important;
}

/* Card/panel styling */
.block {
    background: linear-gradient(180deg, rgba(60,50,35,0.95) 0%, rgba(44,36,22,0.95) 100%) !important;
    border: 1px solid #8B4513 !important;
    border-radius: 8px !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.4) !important;
}

/* Input labels */
label, .label-wrap span {
    color: #D4A574 !important;
    font-size: 0.8125rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.02em !important;
    text-transform: uppercase !important;
}

/* Primary button - Burnt Orange theme */
button.primary {
    background: linear-gradient(135deg, #CC5500 0%, #994400 100%) !important;
    border: 2px solid #E8A63D !important;
    color: #FFF !important;
    font-size: 0.875rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
    padding: 0.625rem 1.25rem !important;
    text-shadow: 1px 1px 2px rgba(0,0,0,0.3);
    transition: all 0.3s ease !important;
}

button.primary:hover {
    background: linear-gradient(135deg, #E86600 0%, #CC5500 100%) !important;
    box-shadow: 0 0 15px rgba(232,166,61,0.5) !important;
    transform: translateY(-1px);
}

/* Secondary button */
button.secondary {
    background: linear-gradient(135deg, #5A5A5A 0%, #3D3D3D 100%) !important;
    border: 1px solid #8B4513 !important;
    color: #D4A574 !important;
    font-size: 0.8125rem !important;
    font-weight: 500 !important;
    padding: 0.5rem 1rem !important;
}

button.secondary:hover {
    background: linear-gradient(135deg, #6B6B6B 0%, #4A4A4A 100%) !important;
    border-color: #E8A63D !important;
}

/* Slider styling */
input[type="range"] {
    accent-color: #CC5500 !important;
}

/* Radio buttons and checkboxes */
input[type="radio"]:checked, input[type="checkbox"]:checked {
    accent-color: #CC5500 !important;
}

/* Radio/checkbox labels */
.wrap label span {
    font-size: 0.8125rem !important;
    text-transform: none !important;
}

/* Image containers */
.image-container, .upload-container {
    border: 2px dashed #8B4513 !important;
    background: rgba(44,36,22,0.8) !important;
    border-radius: 8px !important;
}

/* Markdown text */
.markdown-text, .prose {
    color: #C4A77D !important;
    font-size: 0.875rem !important;
    line-height: 1.6 !important;
}

/* Table styling for legend */
table {
    border-collapse: collapse;
    font-size: 0.8125rem !important;
    background: rgba(44,36,22,0.9) !important;
}

th, td {
    border: 1px solid #8B4513 !important;
    padding: 8px 12px !important;
    color: #D4A574 !important;
}

th {
    background: rgba(139,69,19,0.4) !important;
    color: #E8A63D !important;
}

/* Footer/info text */
.footer, .info {
    color: #8B7355 !important;
}

/* Scrollbar styling */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}

::-webkit-scrollbar-track {
    background: #2C2416;
}

::-webkit-scrollbar-thumb {
    background: #8B4513;
    border-radius: 4px;
}

::-webkit-scrollbar-thumb:hover {
    background: #CC5500;
}
"""

def create_interface():
    with gr.Blocks(title="Offroad Navigation Simulation") as demo:
        gr.Markdown("""
        # 🏜️ Offroad Terrain Navigation
        ### DINOv2 + ConvNeXt Segmentation System
        
        Analyze terrain for safe vehicle navigation through desert and offroad environments.
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                # Input controls
                input_image = gr.Image(label="Input Image", type="numpy")
                
                with gr.Row():
                    test_slider = gr.Slider(
                        minimum=0, 
                        maximum=max(1, len(IMAGE_PATHS)-1), 
                        step=1, 
                        value=0, 
                        label=f"Test Image Index (0-{len(IMAGE_PATHS)-1})"
                    )
                    load_btn = gr.Button("Load Test Image", variant="secondary")
                
                view_mode = gr.Radio(
                    choices=["Navigation Overlay", "Segmentation Classes", "Navigation Only", "Segmentation Only", "Original"],
                    value="Navigation Overlay",
                    label="View Mode"
                )
                
                overlay_alpha = gr.Slider(
                    minimum=0.1, 
                    maximum=0.9, 
                    value=0.4, 
                    step=0.1,
                    label="Overlay Transparency"
                )
                
                apply_desert = gr.Checkbox(
                    value=False, 
                    label="Apply Desert Transform"
                )
                
                show_path = gr.Checkbox(
                    value=True, 
                    label="Show Optimal Path"
                )
                
                process_btn = gr.Button("🔍 Analyze Terrain", variant="primary", size="lg")
            
            with gr.Column(scale=2):
                with gr.Row():
                    output_image = gr.Image(label="Result", type="numpy")
                    nav_overlay = gr.Image(label="Navigation Map", type="numpy")
                
                stats_output = gr.Markdown(label="Statistics")
        
        gr.Markdown("""
        ---
        ### Legend
        | Color | Meaning | Description |
        |-------|---------|-------------|
        | 🟢 Green | Navigable | Dry Grass, Ground Clutter, Landscape |
        | 🔴 Red | Risky | Lush Bushes, Dry Bushes |
        | 🔵 Blue | Non-navigable | Trees, Logs, Rocks, Sky, Background |
        | 🟡 Yellow Line | Optimal Path | Safest route from bottom to top |
        | 🟦 Cyan Circle | Start Point | Vehicle starting position |
        | 🟪 Magenta Circle | End Point | Destination |
        """)
        
        # Event handlers
        load_btn.click(
            fn=load_test_image,
            inputs=[test_slider],
            outputs=[input_image]
        )
        
        process_btn.click(
            fn=process_image,
            inputs=[input_image, overlay_alpha, apply_desert, view_mode, show_path],
            outputs=[output_image, nav_overlay, stats_output]
        )
        
        # Auto-process when image changes
        input_image.change(
            fn=process_image,
            inputs=[input_image, overlay_alpha, apply_desert, view_mode, show_path],
            outputs=[output_image, nav_overlay, stats_output]
        )
        
        # Auto-update when settings change
        for component in [overlay_alpha, apply_desert, view_mode, show_path]:
            component.change(
                fn=process_image,
                inputs=[input_image, overlay_alpha, apply_desert, view_mode, show_path],
                outputs=[output_image, nav_overlay, stats_output]
            )
    
    return demo


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*50)
    print("Starting Interactive Navigation Simulation")
    print("="*50)
    
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
        css=CUSTOM_CSS
    )
