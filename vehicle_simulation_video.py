"""
Vehicle Navigation Video Simulation
Creates a video of a vehicle navigating through desert terrain with navigation overlay.
Includes terrain transformation from tropical to desert appearance.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
import cv2
import os
import glob
from tqdm import tqdm
import math

# ============================================================================
# Configuration
# ============================================================================

# Paths
TEST_IMAGES_DIR = "Offroad_Segmentation_testImages/Offroad_Segmentation_testImages/Color_Images"
SEGMENTATION_DIR = "Offroad_Segmentation_testImages/Offroad_Segmentation_testImages/Segmentation"
OUTPUT_DIR = "simulation_output"
VEHICLE_IMAGE_PATH = "assets/png-clipart-car-dune-buggy-can-am-motorcycles-all-terrain-vehicle-yamaha-four-wheeler-car-motorcycle.png"  # Can-Am UTV vehicle image

# Video settings
VIDEO_FPS = 30
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
SIMULATION_DURATION = 20  # seconds
NUM_FRAMES = 200  # Number of terrain images to use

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

class_names = [
    'Background', 'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes',
    'Ground Clutter', 'Logs', 'Rocks', 'Landscape', 'Sky'
]

# Navigation classification
NAVIGABLE_CLASSES = [3, 5, 8]      # Dry Grass, Ground Clutter, Landscape
RISKY_CLASSES = [2, 4]              # Lush Bushes, Dry Bushes
NON_NAVIGABLE_CLASSES = [0, 1, 6, 7, 9]  # Background, Trees, Logs, Rocks, Sky

# Navigation colors (RGB)
NAV_COLORS = {
    'navigable': (0, 255, 0),       # Green
    'risky': (255, 0, 0),           # Red
    'non_navigable': (0, 100, 255), # Blue
}

# ============================================================================
# Terrain Transformation: Tropical to Desert
# ============================================================================

def transform_to_desert(image):
    """
    Transform tropical terrain to desert appearance.
    - Reduce green tones
    - Add warm/sandy colors
    - Increase contrast
    - Add slight haze for desert atmosphere
    """
    img = np.array(image).astype(np.float32)
    
    # Step 1: Reduce green channel (vegetation removal)
    green_mask = (img[:, :, 1] > img[:, :, 0]) & (img[:, :, 1] > img[:, :, 2])
    img[:, :, 1] = np.where(green_mask, img[:, :, 1] * 0.7, img[:, :, 1])
    
    # Step 2: Shift colors toward warm/sandy tones
    # Increase red slightly
    img[:, :, 0] = np.clip(img[:, :, 0] * 1.15, 0, 255)
    # Reduce blue for warmer look
    img[:, :, 2] = np.clip(img[:, :, 2] * 0.85, 0, 255)
    # Adjust green to yellow-ish
    img[:, :, 1] = np.clip(img[:, :, 1] * 0.95 + 15, 0, 255)
    
    # Step 3: Add sandy/dusty overlay
    sand_color = np.array([210, 180, 140])  # Sandy tan
    alpha = 0.15
    for i in range(3):
        img[:, :, i] = img[:, :, i] * (1 - alpha) + sand_color[i] * alpha
    
    # Step 4: Increase contrast and saturation
    img = np.clip(img, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img)
    
    # Enhance contrast
    enhancer = ImageEnhance.Contrast(pil_img)
    pil_img = enhancer.enhance(1.1)
    
    # Slightly reduce saturation for dusty look
    enhancer = ImageEnhance.Color(pil_img)
    pil_img = enhancer.enhance(0.85)
    
    # Increase brightness slightly
    enhancer = ImageEnhance.Brightness(pil_img)
    pil_img = enhancer.enhance(1.05)
    
    return np.array(pil_img)


def add_desert_haze(image, intensity=0.1):
    """Add subtle desert haze effect."""
    haze_color = np.array([255, 240, 220])  # Warm haze
    img = image.astype(np.float32)
    
    # Create gradient haze (stronger at top/horizon)
    h, w = img.shape[:2]
    gradient = np.linspace(intensity * 2, intensity * 0.5, h)
    gradient = gradient.reshape(-1, 1, 1)
    
    # Apply haze
    for i in range(3):
        img[:, :, i] = img[:, :, i] * (1 - gradient[:, :, 0]) + haze_color[i] * gradient[:, :, 0]
    
    return np.clip(img, 0, 255).astype(np.uint8)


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
    
    for class_id in NAVIGABLE_CLASSES:
        nav_overlay[mask == class_id] = NAV_COLORS['navigable']
    
    for class_id in RISKY_CLASSES:
        nav_overlay[mask == class_id] = NAV_COLORS['risky']
    
    for class_id in NON_NAVIGABLE_CLASSES:
        nav_overlay[mask == class_id] = NAV_COLORS['non_navigable']
    
    return nav_overlay


def blend_overlay(original, overlay, alpha=0.35):
    """Blend navigation overlay with original image."""
    return cv2.addWeighted(original, 1 - alpha, overlay, alpha, 0)


def get_navigation_stats(mask):
    """Calculate navigation statistics from mask."""
    total_pixels = mask.size
    navigable = sum(np.sum(mask == c) for c in NAVIGABLE_CLASSES)
    risky = sum(np.sum(mask == c) for c in RISKY_CLASSES)
    non_navigable = sum(np.sum(mask == c) for c in NON_NAVIGABLE_CLASSES)
    
    return {
        'navigable': (navigable / total_pixels) * 100,
        'risky': (risky / total_pixels) * 100,
        'non_navigable': (non_navigable / total_pixels) * 100
    }


# ============================================================================
# Vehicle Rendering
# ============================================================================

# Global vehicle image cache
_vehicle_image_cache = None

def load_vehicle_image():
    """Load and cache the vehicle image."""
    global _vehicle_image_cache
    
    if _vehicle_image_cache is not None:
        return _vehicle_image_cache
    
    if os.path.exists(VEHICLE_IMAGE_PATH):
        # Load image with alpha channel
        vehicle_img = cv2.imread(VEHICLE_IMAGE_PATH, cv2.IMREAD_UNCHANGED)
        if vehicle_img is not None:
            # Convert BGR to RGB if needed
            if len(vehicle_img.shape) == 3:
                if vehicle_img.shape[2] == 4:
                    # Has alpha channel - convert BGRA to RGBA
                    vehicle_img = cv2.cvtColor(vehicle_img, cv2.COLOR_BGRA2RGBA)
                else:
                    # No alpha - convert BGR to RGB and add alpha
                    vehicle_img = cv2.cvtColor(vehicle_img, cv2.COLOR_BGR2RGB)
                    # Create alpha from white background
                    gray = cv2.cvtColor(vehicle_img, cv2.COLOR_RGB2GRAY)
                    _, alpha = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
                    vehicle_img = np.dstack([vehicle_img, alpha])
            
            _vehicle_image_cache = vehicle_img
            print(f"✅ Loaded vehicle image: {VEHICLE_IMAGE_PATH}")
            return _vehicle_image_cache
    
    print(f"⚠️ Vehicle image not found at {VEHICLE_IMAGE_PATH}, using fallback")
    return None


def rotate_image(image, angle):
    """Rotate image around center with transparency."""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    
    # Get rotation matrix
    M = cv2.getRotationMatrix2D(center, -angle, 1.0)
    
    # Calculate new bounding box
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    
    # Adjust rotation matrix
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]
    
    # Rotate with transparent border
    rotated = cv2.warpAffine(image, M, (new_w, new_h), 
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(0, 0, 0, 0))
    return rotated


def overlay_image_alpha(background, overlay, x, y):
    """Overlay an RGBA image on a background at position (x, y)."""
    bg = background.copy()
    
    h, w = overlay.shape[:2]
    bg_h, bg_w = bg.shape[:2]
    
    # Calculate crop region
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(bg_w, x + w)
    y2 = min(bg_h, y + h)
    
    # Calculate overlay region
    ox1 = max(0, -x)
    oy1 = max(0, -y)
    ox2 = ox1 + (x2 - x1)
    oy2 = oy1 + (y2 - y1)
    
    if x2 <= x1 or y2 <= y1:
        return bg
    
    # Get regions
    overlay_region = overlay[oy1:oy2, ox1:ox2]
    bg_region = bg[y1:y2, x1:x2]
    
    # Get alpha channel
    if overlay_region.shape[2] == 4:
        alpha = overlay_region[:, :, 3:4] / 255.0
        rgb = overlay_region[:, :, :3]
    else:
        alpha = np.ones((overlay_region.shape[0], overlay_region.shape[1], 1))
        rgb = overlay_region
    
    # Blend
    blended = (rgb * alpha + bg_region * (1 - alpha)).astype(np.uint8)
    bg[y1:y2, x1:x2] = blended
    
    return bg


def draw_vehicle(image, position, size=80, rotation=0):
    """Draw a vehicle on the image using the loaded vehicle image."""
    img = image.copy()
    cx, cy = int(position[0]), int(position[1])
    
    # Try to use loaded vehicle image
    vehicle_img = load_vehicle_image()
    
    if vehicle_img is not None:
        # Resize vehicle image
        vh, vw = vehicle_img.shape[:2]
        aspect = vw / vh
        new_h = size
        new_w = int(size * aspect)
        
        resized = cv2.resize(vehicle_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Rotate vehicle (add 90 degrees since image faces right, we want it to face up)
        rotated = rotate_image(resized, rotation + 90)
        
        # Calculate position to center vehicle
        rh, rw = rotated.shape[:2]
        x = cx - rw // 2
        y = cy - rh // 2
        
        # Overlay on image
        img = overlay_image_alpha(img, rotated, x, y)
        
        # Add direction indicator
        angle_rad = np.radians(rotation)
        arrow_len = size * 0.7
        front_x = int(cx + arrow_len * np.sin(angle_rad))
        front_y = int(cy - arrow_len * np.cos(angle_rad))
        cv2.arrowedLine(img, (cx, cy), (front_x, front_y), (0, 255, 255), 2, tipLength=0.4)
        
    else:
        # Fallback to simple shape drawing
        half_w = size // 3
        half_h = size // 2
        
        pts = np.array([
            [-half_w, -half_h],
            [half_w, -half_h],
            [half_w, half_h],
            [-half_w, half_h]
        ], dtype=np.float32)
        
        angle_rad = np.radians(rotation)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        
        rotated_pts = pts @ rotation_matrix.T
        rotated_pts[:, 0] += cx
        rotated_pts[:, 1] += cy
        rotated_pts = rotated_pts.astype(np.int32)
        
        cv2.fillPoly(img, [rotated_pts], (255, 140, 0))
        cv2.polylines(img, [rotated_pts], True, (0, 0, 0), 2)
        
        # Direction arrow
        arrow_len = size * 0.8
        front_x = int(cx + arrow_len * np.sin(angle_rad))
        front_y = int(cy - arrow_len * np.cos(angle_rad))
        cv2.arrowedLine(img, (cx, cy), (front_x, front_y), (255, 255, 255), 3, tipLength=0.4)
    
    return img


def draw_trail(image, trail_points, color=(255, 200, 100), thickness=3):
    """Draw vehicle trail on image."""
    img = image.copy()
    if len(trail_points) > 1:
        for i in range(1, len(trail_points)):
            alpha = i / len(trail_points)
            pt1 = tuple(map(int, trail_points[i-1]))
            pt2 = tuple(map(int, trail_points[i]))
            cv2.line(img, pt1, pt2, color, max(1, int(thickness * alpha)))
    return img


# ============================================================================
# HUD (Heads-Up Display)
# ============================================================================

def draw_hud(image, stats, vehicle_info, frame_num, total_frames):
    """Draw heads-up display with navigation info."""
    img = image.copy()
    h, w = img.shape[:2]
    
    # Semi-transparent panel background
    overlay = img.copy()
    
    # Left panel - Stats
    cv2.rectangle(overlay, (10, 10), (250, 180), (30, 30, 30), -1)
    cv2.rectangle(overlay, (10, 10), (250, 180), (100, 100, 100), 2)
    
    # Right panel - Vehicle info
    cv2.rectangle(overlay, (w - 260, 10), (w - 10, 140), (30, 30, 30), -1)
    cv2.rectangle(overlay, (w - 260, 10), (w - 10, 140), (100, 100, 100), 2)
    
    # Bottom panel - Progress
    cv2.rectangle(overlay, (10, h - 50), (w - 10, h - 10), (30, 30, 30), -1)
    
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
    
    # Title
    cv2.putText(img, "NAVIGATION ANALYSIS", (20, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    # Stats bars
    bar_width = 180
    bar_height = 15
    y_start = 55
    
    # Navigable bar
    cv2.putText(img, f"Navigable: {stats['navigable']:.1f}%", (20, y_start), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.rectangle(img, (20, y_start + 5), (20 + bar_width, y_start + 5 + bar_height), (50, 50, 50), -1)
    cv2.rectangle(img, (20, y_start + 5), (20 + int(bar_width * stats['navigable'] / 100), y_start + 5 + bar_height), (0, 255, 0), -1)
    
    # Risky bar
    y_start += 40
    cv2.putText(img, f"Risky: {stats['risky']:.1f}%", (20, y_start), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    cv2.rectangle(img, (20, y_start + 5), (20 + bar_width, y_start + 5 + bar_height), (50, 50, 50), -1)
    cv2.rectangle(img, (20, y_start + 5), (20 + int(bar_width * stats['risky'] / 100), y_start + 5 + bar_height), (0, 0, 255), -1)
    
    # Non-navigable bar
    y_start += 40
    cv2.putText(img, f"Blocked: {stats['non_navigable']:.1f}%", (20, y_start), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 100, 0), 1)
    cv2.rectangle(img, (20, y_start + 5), (20 + bar_width, y_start + 5 + bar_height), (50, 50, 50), -1)
    cv2.rectangle(img, (20, y_start + 5), (20 + int(bar_width * stats['non_navigable'] / 100), y_start + 5 + bar_height), (255, 100, 0), -1)
    
    # Vehicle info (right panel)
    cv2.putText(img, "VEHICLE STATUS", (w - 250, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(img, f"Position: ({vehicle_info['x']:.0f}, {vehicle_info['y']:.0f})", (w - 250, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(img, f"Heading: {vehicle_info['rotation']:.0f} deg", (w - 250, 85), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(img, f"Speed: {vehicle_info['speed']:.1f} m/s", (w - 250, 110), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(img, f"Terrain: {vehicle_info['terrain']}", (w - 250, 135), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    # Progress bar (bottom)
    progress = frame_num / total_frames
    cv2.putText(img, f"Simulation Progress: {progress*100:.1f}%", (20, h - 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    progress_width = w - 350
    cv2.rectangle(img, (250, h - 35), (250 + progress_width, h - 20), (50, 50, 50), -1)
    cv2.rectangle(img, (250, h - 35), (250 + int(progress_width * progress), h - 20), (0, 200, 255), -1)
    
    # Frame counter
    cv2.putText(img, f"Frame: {frame_num}/{total_frames}", (w - 150, h - 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    return img


def draw_legend(image):
    """Draw color legend on image."""
    img = image.copy()
    h, w = img.shape[:2]
    
    # Legend box
    legend_x = w - 180
    legend_y = h - 130
    
    overlay = img.copy()
    cv2.rectangle(overlay, (legend_x - 10, legend_y - 10), (w - 10, h - 55), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
    
    cv2.putText(img, "LEGEND", (legend_x, legend_y + 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Color boxes
    cv2.rectangle(img, (legend_x, legend_y + 20), (legend_x + 15, legend_y + 35), (0, 255, 0), -1)
    cv2.putText(img, "Navigable", (legend_x + 20, legend_y + 33), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    
    cv2.rectangle(img, (legend_x, legend_y + 40), (legend_x + 15, legend_y + 55), (0, 0, 255), -1)
    cv2.putText(img, "Risky", (legend_x + 20, legend_y + 53), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    
    cv2.rectangle(img, (legend_x, legend_y + 60), (legend_x + 15, legend_y + 75), (255, 100, 0), -1)
    cv2.putText(img, "Non-Navigable", (legend_x + 20, legend_y + 73), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    
    return img


# ============================================================================
# Vehicle Path Planning
# ============================================================================

def generate_vehicle_path(width, height, num_points=100):
    """Generate a smooth vehicle path through the terrain."""
    # Create waypoints
    waypoints = [
        (width * 0.5, height * 0.85),   # Start at bottom center
        (width * 0.3, height * 0.7),
        (width * 0.4, height * 0.55),
        (width * 0.6, height * 0.5),
        (width * 0.7, height * 0.45),
        (width * 0.5, height * 0.35),
        (width * 0.35, height * 0.3),
        (width * 0.55, height * 0.2),   # End near top
    ]
    
    # Interpolate smooth path using cubic spline
    from scipy.interpolate import CubicSpline
    
    t = np.linspace(0, 1, len(waypoints))
    t_new = np.linspace(0, 1, num_points)
    
    xs = [p[0] for p in waypoints]
    ys = [p[1] for p in waypoints]
    
    cs_x = CubicSpline(t, xs)
    cs_y = CubicSpline(t, ys)
    
    path = [(cs_x(ti), cs_y(ti)) for ti in t_new]
    
    # Calculate rotations
    rotations = []
    for i in range(len(path)):
        if i < len(path) - 1:
            dx = path[i+1][0] - path[i][0]
            dy = path[i+1][1] - path[i][1]
            angle = np.degrees(np.arctan2(dx, -dy))
            rotations.append(angle)
        else:
            rotations.append(rotations[-1])
    
    return path, rotations


def generate_simple_path(width, height, num_points=100):
    """Generate a simple curved path (no scipy required)."""
    path = []
    rotations = []
    
    for i in range(num_points):
        t = i / num_points
        
        # Create a winding path
        x = width * (0.3 + 0.4 * np.sin(t * 2 * np.pi * 0.5) + 0.1 * np.sin(t * 4 * np.pi))
        y = height * (0.85 - t * 0.65)  # Move from bottom to top
        
        path.append((x, y))
    
    # Calculate rotations
    for i in range(len(path)):
        if i < len(path) - 1:
            dx = path[i+1][0] - path[i][0]
            dy = path[i+1][1] - path[i][1]
            angle = np.degrees(np.arctan2(dx, -dy))
            rotations.append(angle)
        else:
            rotations.append(rotations[-1] if rotations else 0)
    
    return path, rotations


# ============================================================================
# Main Simulation
# ============================================================================

def create_simulation_video(output_path="simulation_output/desert_navigation.mp4", 
                            num_frames=200, use_desert_transform=True):
    """Create the vehicle navigation simulation video."""
    
    print("=" * 60)
    print("🚗 Desert Terrain Vehicle Navigation Simulation")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Load terrain images
    image_files = sorted(glob.glob(os.path.join(TEST_IMAGES_DIR, "*.png")))[:num_frames]
    print(f"📷 Found {len(image_files)} terrain images")
    
    if not image_files:
        print("❌ No images found! Please check the path.")
        return
    
    # Load first image to get dimensions
    sample_img = np.array(Image.open(image_files[0]).convert('RGB'))
    img_h, img_w = sample_img.shape[:2]
    
    # Generate vehicle path
    print("🛤️ Generating vehicle path...")
    try:
        path, rotations = generate_vehicle_path(img_w, img_h, len(image_files))
    except ImportError:
        print("   (Using simple path - scipy not available)")
        path, rotations = generate_simple_path(img_w, img_h, len(image_files))
    
    # Initialize video writer
    output_size = (VIDEO_WIDTH, VIDEO_HEIGHT)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_out = cv2.VideoWriter(output_path, fourcc, VIDEO_FPS, output_size)
    
    print(f"🎬 Creating video: {output_path}")
    print(f"   Resolution: {VIDEO_WIDTH}x{VIDEO_HEIGHT}")
    print(f"   FPS: {VIDEO_FPS}")
    print(f"   Frames: {len(image_files)}")
    print(f"   Desert Transform: {'Enabled' if use_desert_transform else 'Disabled'}")
    print("-" * 60)
    
    trail = []  # Vehicle trail
    max_trail_length = 50
    
    for frame_idx, img_path in enumerate(tqdm(image_files, desc="Rendering")):
        # Load image and mask
        img_name = os.path.basename(img_path)
        mask_path = os.path.join(SEGMENTATION_DIR, img_name)
        
        image = np.array(Image.open(img_path).convert('RGB'))
        
        if os.path.exists(mask_path):
            mask = convert_mask(np.array(Image.open(mask_path)))
        else:
            mask = np.ones(image.shape[:2], dtype=np.uint8) * 8
        
        # Apply desert transformation
        if use_desert_transform:
            image = transform_to_desert(image)
            image = add_desert_haze(image, intensity=0.08)
        
        # Create navigation overlay
        nav_overlay = create_navigation_overlay(mask)
        result = blend_overlay(image, nav_overlay, alpha=0.35)
        
        # Get vehicle position and rotation
        vx, vy = path[frame_idx]
        vrot = rotations[frame_idx]
        
        # Update trail
        trail.append((vx, vy))
        if len(trail) > max_trail_length:
            trail.pop(0)
        
        # Draw trail and vehicle
        result = draw_trail(result, trail)
        result = draw_vehicle(result, (vx, vy), size=100, rotation=vrot)
        
        # Get stats
        stats = get_navigation_stats(mask)
        
        # Get terrain at vehicle position
        vx_int, vy_int = int(vx), int(vy)
        if 0 <= vy_int < mask.shape[0] and 0 <= vx_int < mask.shape[1]:
            terrain_class = class_names[mask[vy_int, vx_int]]
        else:
            terrain_class = "Unknown"
        
        vehicle_info = {
            'x': vx,
            'y': vy,
            'rotation': vrot,
            'speed': 5.0 + 2.0 * np.sin(frame_idx * 0.1),
            'terrain': terrain_class
        }
        
        # Draw HUD
        result = draw_hud(result, stats, vehicle_info, frame_idx + 1, len(image_files))
        result = draw_legend(result)
        
        # Resize for output
        result = cv2.resize(result, output_size)
        
        # Convert RGB to BGR for OpenCV
        result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        
        # Write frame
        video_out.write(result_bgr)
    
    video_out.release()
    
    print("-" * 60)
    print(f"✅ Video saved to: {output_path}")
    print(f"   Duration: {len(image_files) / VIDEO_FPS:.1f} seconds")
    print("=" * 60)
    
    return output_path


def create_comparison_video(output_path="simulation_output/terrain_comparison.mp4", 
                           num_frames=100):
    """Create a side-by-side comparison video showing original vs desert terrain."""
    
    print("=" * 60)
    print("🏜️ Creating Terrain Comparison Video (Tropical vs Desert)")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Load terrain images
    image_files = sorted(glob.glob(os.path.join(TEST_IMAGES_DIR, "*.png")))[:num_frames]
    print(f"📷 Found {len(image_files)} terrain images")
    
    if not image_files:
        print("❌ No images found!")
        return
    
    # Video settings
    output_size = (1280, 480)  # Side by side
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_out = cv2.VideoWriter(output_path, fourcc, VIDEO_FPS, output_size)
    
    print(f"🎬 Creating comparison video: {output_path}")
    
    for frame_idx, img_path in enumerate(tqdm(image_files, desc="Rendering")):
        # Load original image
        original = np.array(Image.open(img_path).convert('RGB'))
        
        # Create desert version
        desert = transform_to_desert(original)
        desert = add_desert_haze(desert, intensity=0.08)
        
        # Resize both to half width
        half_width = output_size[0] // 2
        original_resized = cv2.resize(original, (half_width, output_size[1]))
        desert_resized = cv2.resize(desert, (half_width, output_size[1]))
        
        # Create side-by-side
        combined = np.hstack([original_resized, desert_resized])
        
        # Add labels
        cv2.putText(combined, "ORIGINAL (Tropical)", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(combined, "TRANSFORMED (Desert)", (half_width + 20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Add divider line
        cv2.line(combined, (half_width, 0), (half_width, output_size[1]), (255, 255, 255), 2)
        
        # Convert to BGR
        combined_bgr = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
        
        video_out.write(combined_bgr)
    
    video_out.release()
    
    print(f"✅ Comparison video saved to: {output_path}")
    print("=" * 60)
    
    return output_path


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  DESERT TERRAIN VEHICLE NAVIGATION SIMULATOR")
    print("=" * 60 + "\n")
    
    # Create main simulation video
    create_simulation_video(
        output_path="simulation_output/desert_navigation.mp4",
        num_frames=150,
        use_desert_transform=True
    )
    
    # Create comparison video
    create_comparison_video(
        output_path="simulation_output/terrain_comparison.mp4",
        num_frames=100
    )
    
    print("\n🎉 All videos created successfully!")
    print("   Check the 'simulation_output' folder for the videos.")
