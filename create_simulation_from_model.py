"""
Simulation Video Generator using Trained DINOv2 Segmentation Model
Creates navigation overlay video with Can-Am UTV vehicle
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

# ============================================================================
# Model Architecture (must match training)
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

# Class labels
CLASS_NAMES = [
    'Background', 'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes',
    'Ground Clutter', 'Logs', 'Rocks', 'Landscape', 'Sky'
]

# Navigation classification:
# - Navigable (GREEN): Dry Grass (3), Ground Clutter (5), Landscape (8)
# - Risky (ORANGE): Lush Bushes (2), Dry Bushes (4)
# - Non-navigable (RED): Background (0), Trees (1), Logs (6), Rocks (7), Sky (9)

NAVIGABLE_CLASSES = {3, 5, 8}      # Can drive safely
RISKY_CLASSES = {2, 4}             # Proceed with caution
NON_NAVIGABLE_CLASSES = {0, 1, 6, 7, 9}  # Cannot drive

# Colors (BGR for OpenCV)
COLOR_NAVIGABLE = (0, 255, 0)      # Green
COLOR_RISKY = (0, 165, 255)        # Orange
COLOR_NON_NAVIGABLE = (0, 0, 255)  # Red

# Image dimensions (must match training)
W = int(((960 / 2) // 14) * 14)  # 476
H = int(((540 / 2) // 14) * 14)  # 266


# ============================================================================
# Model Loading
# ============================================================================

def load_models(model_path, device):
    """Load DINOv2 backbone and trained segmentation head."""
    print("Loading DINOv2 backbone (dinov2_vits14)...")
    backbone = torch.hub.load(repo_or_dir="facebookresearch/dinov2", model="dinov2_vits14")
    backbone.eval()
    backbone.to(device)
    print("Backbone loaded!")
    
    # DINOv2-small has embedding dim 384
    n_embedding = 384
    n_classes = 10
    
    print(f"Loading segmentation head from {model_path}...")
    classifier = SegmentationHeadConvNeXt(
        in_channels=n_embedding,
        out_channels=n_classes,
        tokenW=W // 14,
        tokenH=H // 14
    )
    classifier.load_state_dict(torch.load(model_path, map_location=device))
    classifier.to(device)
    classifier.eval()
    print("Classifier loaded!")
    
    return backbone, classifier


# ============================================================================
# Inference
# ============================================================================

def get_transforms():
    """Get image transforms matching training."""
    return transforms.Compose([
        transforms.Resize((H, W)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def predict_segmentation(image, backbone, classifier, device, transform):
    """Run inference on a single image and return predicted mask."""
    # Transform image
    img_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        # Extract features
        features = backbone.forward_features(img_tensor)["x_norm_patchtokens"]
        # Get logits
        logits = classifier(features)
        # Upsample to image size
        outputs = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        # Get predicted classes
        mask = torch.argmax(outputs, dim=1).squeeze(0).cpu().numpy()
    
    return mask


# ============================================================================
# Navigation Overlay
# ============================================================================

def create_navigation_overlay(mask):
    """Create colored navigation overlay from segmentation mask."""
    h, w = mask.shape
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    
    for class_id in range(10):
        if class_id in NAVIGABLE_CLASSES:
            overlay[mask == class_id] = COLOR_NAVIGABLE
        elif class_id in RISKY_CLASSES:
            overlay[mask == class_id] = COLOR_RISKY
        else:
            overlay[mask == class_id] = COLOR_NON_NAVIGABLE
    
    return overlay


def apply_desert_transform(image):
    """Transform image to have desert-like appearance."""
    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    
    # Reduce saturation
    hsv[:, :, 1] = hsv[:, :, 1] * 0.65
    
    # Shift hue towards warm tones
    hsv[:, :, 0] = np.clip(hsv[:, :, 0] + 10, 0, 179)
    
    # Convert back
    hsv = hsv.astype(np.uint8)
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    # Add warm color cast
    result = result.astype(np.float32)
    result[:, :, 2] = np.clip(result[:, :, 2] * 1.1, 0, 255)  # Boost red
    result[:, :, 1] = result[:, :, 1] * 0.95  # Reduce green slightly
    result[:, :, 0] = result[:, :, 0] * 0.85  # Reduce blue
    
    return result.astype(np.uint8)


def load_vehicle_image(vehicle_path, target_width=80):
    """Load and prepare vehicle image with transparency."""
    vehicle = cv2.imread(vehicle_path, cv2.IMREAD_UNCHANGED)
    if vehicle is None:
        print(f"Warning: Could not load vehicle image from {vehicle_path}")
        return None, None
    
    # Calculate height maintaining aspect ratio
    aspect_ratio = vehicle.shape[0] / vehicle.shape[1]
    target_height = int(target_width * aspect_ratio)
    vehicle = cv2.resize(vehicle, (target_width, target_height))
    
    # Extract alpha channel if present
    if vehicle.shape[2] == 4:
        alpha = vehicle[:, :, 3] / 255.0
        vehicle_bgr = vehicle[:, :, :3]
    else:
        alpha = np.ones((vehicle.shape[0], vehicle.shape[1]))
        vehicle_bgr = vehicle
    
    return vehicle_bgr, alpha


def overlay_vehicle(frame, vehicle_bgr, alpha, x, y):
    """Overlay vehicle on frame at specified position."""
    h, w = vehicle_bgr.shape[:2]
    fh, fw = frame.shape[:2]
    
    # Calculate safe bounds
    y1 = max(0, y)
    y2 = min(fh, y + h)
    x1 = max(0, x)
    x2 = min(fw, x + w)
    
    # Calculate corresponding vehicle region
    vy1 = y1 - y
    vy2 = vy1 + (y2 - y1)
    vx1 = x1 - x
    vx2 = vx1 + (x2 - x1)
    
    if y2 <= y1 or x2 <= x1:
        return frame
    
    # Blend
    roi = frame[y1:y2, x1:x2]
    vehicle_roi = vehicle_bgr[vy1:vy2, vx1:vx2]
    alpha_roi = alpha[vy1:vy2, vx1:vx2]
    
    for c in range(3):
        roi[:, :, c] = (alpha_roi * vehicle_roi[:, :, c] + (1 - alpha_roi) * roi[:, :, c])
    
    frame[y1:y2, x1:x2] = roi
    return frame


def create_blended_frame(original, overlay, alpha=0.4):
    """Blend original image with navigation overlay."""
    blended = cv2.addWeighted(original, 1 - alpha, overlay, alpha, 0)
    return blended


# ============================================================================
# Video Generation
# ============================================================================

def generate_simulation_video(
    image_paths,
    backbone,
    classifier,
    device,
    transform,
    output_path,
    vehicle_path=None,
    fps=5,
    apply_desert=True
):
    """Generate simulation video with model predictions."""
    
    print(f"\nProcessing {len(image_paths)} images...")
    
    # Load vehicle
    vehicle_bgr, vehicle_alpha = None, None
    if vehicle_path and os.path.exists(vehicle_path):
        vehicle_bgr, vehicle_alpha = load_vehicle_image(vehicle_path, target_width=100)
        print(f"Loaded vehicle image from {vehicle_path}")
    
    # Process first image to get dimensions
    first_img = Image.open(image_paths[0]).convert("RGB")
    first_img_resized = first_img.resize((W, H))
    
    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (W * 2, H))  # Side by side
    
    # Vehicle path animation (simple left-to-right motion)
    vehicle_y = H - 100  # Near bottom
    
    for idx, img_path in enumerate(image_paths):
        print(f"  Frame {idx+1}/{len(image_paths)}: {os.path.basename(img_path)}")
        
        # Load image
        pil_img = Image.open(img_path).convert("RGB")
        
        # Run inference
        mask = predict_segmentation(pil_img, backbone, classifier, device, transform)
        
        # Create overlay
        nav_overlay = create_navigation_overlay(mask)
        
        # Original image (resized)
        original = cv2.cvtColor(np.array(pil_img.resize((W, H))), cv2.COLOR_RGB2BGR)
        
        # Apply desert transform if enabled
        if apply_desert:
            original = apply_desert_transform(original)
        
        # Create blended view
        blended = create_blended_frame(original, nav_overlay, alpha=0.35)
        
        # Add vehicle if available
        if vehicle_bgr is not None:
            # Animate vehicle across frame
            vehicle_x = int((idx / len(image_paths)) * (W - 120)) + 20
            blended = overlay_vehicle(blended, vehicle_bgr, vehicle_alpha, vehicle_x, vehicle_y)
        
        # Create side-by-side frame: Original | Blended with overlay
        combined = np.hstack([original, blended])
        
        # Add labels
        cv2.putText(combined, "Desert Terrain View", (10, 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(combined, "Navigation Overlay", (W + 10, 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add legend
        cv2.rectangle(combined, (W + 10, H - 70), (W + 25, H - 55), COLOR_NAVIGABLE, -1)
        cv2.putText(combined, "Navigable", (W + 30, H - 57), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        cv2.rectangle(combined, (W + 10, H - 50), (W + 25, H - 35), COLOR_RISKY, -1)
        cv2.putText(combined, "Caution", (W + 30, H - 37), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        cv2.rectangle(combined, (W + 10, H - 30), (W + 25, H - 15), COLOR_NON_NAVIGABLE, -1)
        cv2.putText(combined, "Obstacle", (W + 30, H - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Write frame (duplicate for smooth video)
        for _ in range(3):  # Each image shows for 3 frames
            out.write(combined)
    
    out.release()
    print(f"\nVideo saved to: {output_path}")


# ============================================================================
# Main
# ============================================================================

def main():
    # Setup
    script_dir = os.path.dirname(os.path.abspath(__file__))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Paths
    model_path = os.path.join(script_dir, 'Offroad_Segmentation_Scripts', 'segmentation_head.pth')
    test_images_dir = os.path.join(script_dir, 'Offroad_Segmentation_testImages', 'Offroad_Segmentation_testImages', 'Color_Images')
    vehicle_path = os.path.join(script_dir, 'assets', 'png-clipart-car-dune-buggy-can-am-motorcycles-all-terrain-vehicle-yamaha-four-wheeler-car-motorcycle.png')
    output_dir = os.path.join(script_dir, 'simulation_output')
    os.makedirs(output_dir, exist_ok=True)
    
    # Check paths
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}")
        return
    
    if not os.path.exists(test_images_dir):
        print(f"ERROR: Test images not found at {test_images_dir}")
        return
    
    # Load models
    backbone, classifier = load_models(model_path, device)
    transform = get_transforms()
    
    # Get test images
    image_paths = sorted(glob(os.path.join(test_images_dir, '*.png')))
    if not image_paths:
        image_paths = sorted(glob(os.path.join(test_images_dir, '*.jpg')))
    
    if not image_paths:
        print(f"ERROR: No images found in {test_images_dir}")
        return
    
    print(f"Found {len(image_paths)} test images")
    
    # Limit to reasonable number for video
    max_frames = 30
    if len(image_paths) > max_frames:
        print(f"Using first {max_frames} images for video")
        image_paths = image_paths[:max_frames]
    
    # Generate video
    output_path = os.path.join(output_dir, 'model_navigation_simulation.mp4')
    generate_simulation_video(
        image_paths=image_paths,
        backbone=backbone,
        classifier=classifier,
        device=device,
        transform=transform,
        output_path=output_path,
        vehicle_path=None,
        fps=5,
        apply_desert=True
    )
    
    print("\n" + "="*50)
    print("SIMULATION COMPLETE!")
    print("="*50)
    print(f"Output video: {output_path}")


if __name__ == "__main__":
    main()
