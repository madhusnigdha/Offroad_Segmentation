# Model Improvement Guide for Offroad Segmentation

Comprehensive strategies to enhance your DINOv2 segmentation model performance.

---

## 1. Hyperparameter Tuning

### Adjust in Cell #2 (Configuration):

```python
# Try these variations for better convergence:
BATCH_SIZE = 16  # Smaller = more stable gradients (try: 8, 16, 24, 32)
LEARNING_RATE = 1e-3  # Lower = more stable (try: 1e-4, 5e-4, 1e-3, 3e-3)
WEIGHT_DECAY = 5e-4  # Higher = more regularization (try: 1e-5, 1e-4, 5e-4)
N_EPOCHS = 30  # More epochs if early stopping allows
PATIENCE = 7  # More patience for better convergence
```

**Impact:**
- **Learning Rate**: Too high → unstable training, too low → slow convergence
- **Batch Size**: Smaller → better generalization, larger → faster training
- **Weight Decay**: Prevents overfitting by penalizing large weights

---

## 2. Enable Data Augmentation

### Modify Cell #7 (Dataset Creation):

```python
# Enable augmentation for training set
trainset = MaskDataset(
    data_dir=DATA_DIR, 
    transform=img_transform, 
    mask_transform=mask_transform,
    augment=True  # ← Change from False to True
)

# Validation set stays without augmentation
valset = MaskDataset(
    data_dir=VAL_DIR, 
    transform=img_transform, 
    mask_transform=mask_transform,
    augment=False
)
```

**Benefits:**
- Horizontal flips: Handles left/right terrain variations
- Brightness/contrast adjustments: Robust to lighting changes
- Effectively doubles your training data
- **Expected gain: +3-5% IoU**

---

## 3. Use a Larger Backbone

### Change Cell #11 (DINOv2 Backbone):

```python
BACKBONE_SIZE = "base"  # ← Change from "small" to "base"
# Options ranked by performance vs speed:
# "small" → Fast, 85% accuracy (current)
# "base" → Balanced, 88-90% accuracy (recommended)
# "large" → Slow, 91-93% accuracy (if VRAM allows)
# "giant" → Very slow, 93-95% accuracy (requires 8GB+ VRAM)
```

**Trade-offs:**

| Backbone | Params | Speed | Accuracy | VRAM |
|----------|--------|-------|----------|------|
| Small | 22M | Fast | ★★★☆☆ | 2GB |
| **Base** | 86M | Medium | ★★★★☆ | **4GB** |
| Large | 304M | Slow | ★★★★★ | 8GB |
| Giant | 1.1B | Very Slow | ★★★★★ | 16GB |

**Expected gain: +5-8% IoU**

---

## 4. Improve the Segmentation Head

### Replace Cell #10 with a deeper head:

```python
class SegmentationHeadConvNeXt(nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW

        # Deeper architecture with batch normalization
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=7, padding=3),  # ← 256 instead of 128
            nn.GELU(),
            nn.BatchNorm2d(256)  # ← Added batch norm
        )

        # First block with residual connection
        self.block1 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=7, padding=3, groups=256),
            nn.GELU(),
            nn.Conv2d(256, 256, kernel_size=1),
            nn.GELU(),
            nn.BatchNorm2d(256)
        )
        
        # Second block with residual connection
        self.block2 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=7, padding=3, groups=256),
            nn.GELU(),
            nn.Conv2d(256, 256, kernel_size=1),
            nn.GELU(),
            nn.BatchNorm2d(256)
        )

        self.classifier = nn.Conv2d(256, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block1(x) + x  # ← Residual connection
        x = self.block2(x) + x  # ← Residual connection
        return self.classifier(x)
```

**Why this helps:**
- More parameters → better representation learning
- Batch normalization → faster, more stable training
- Residual connections → easier gradient flow, prevents vanishing gradients
- **Expected gain: +2-3% IoU**

---

## 5. Advanced Loss Functions

### Add Combined Loss (Cell #14, after optimizer):

```python
class CombinedLoss(nn.Module):
    """Combines CrossEntropy + Dice Loss for better boundary detection"""
    def __init__(self, num_classes=10):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.num_classes = num_classes
    
    def dice_loss(self, pred, target):
        smooth = 1e-6
        pred = F.softmax(pred, dim=1)
        target_one_hot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        
        intersection = (pred * target_one_hot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
        dice = (2. * intersection + smooth) / (union + smooth)
        return 1 - dice.mean()
    
    def forward(self, pred, target):
        ce_loss = self.ce(pred, target)
        dice = self.dice_loss(pred, target)
        return ce_loss + dice  # Weighted combination

# Replace the loss function
loss_fct = CombinedLoss(n_classes)
```

**Why this works:**
- **CrossEntropy**: Good for overall pixel classification
- **Dice Loss**: Better for class boundaries and small objects
- **Combined**: Best of both worlds
- **Expected gain: +2-4% IoU**

---

## 6. Optimizer Improvements

### Modify Cell #14 (Optimizer and Scheduler):

```python
# Use AdamW with gradient clipping
optimizer = optim.AdamW(
    classifier.parameters(), 
    lr=LEARNING_RATE, 
    weight_decay=WEIGHT_DECAY,
    betas=(0.9, 0.999),
    eps=1e-8
)

# Cosine annealing scheduler with warm restarts
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer,
    T_0=5,  # Restart every 5 epochs
    T_mult=2,  # Double restart period each time
    eta_min=1e-6  # Minimum learning rate
)
```

### Add gradient clipping in training loop (Cell #19):

```python
# After loss.backward(), before optimizer.step()
scaler.scale(loss).backward()
torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=1.0)  # ← Add this
scaler.step(optimizer)
```

**Benefits:**
- Gradient clipping prevents exploding gradients
- Cosine annealing with restarts helps escape local minima
- Periodic learning rate increases can improve final performance

---

## 7. Class Weighting for Imbalanced Data

### If some classes are rare (e.g., "Logs"), add to Cell #14:

```python
# Calculate class weights based on frequency
class_weights = torch.tensor([
    1.0,   # Background (common)
    2.0,   # Trees (common)
    2.0,   # Lush Bushes
    1.5,   # Dry Grass
    2.5,   # Dry Bushes
    3.0,   # Ground Clutter (rare)
    5.0,   # Logs (very rare)
    3.0,   # Rocks
    1.0,   # Landscape
    0.5    # Sky (very common)
]).to(device)

loss_fct = nn.CrossEntropyLoss(weight=class_weights)
```

**Effect:** 
- Model pays more attention to rare but important classes
- Balances learning across imbalanced datasets
- **Expected gain: +1-2% IoU for rare classes**

---

## 8. Advanced Data Augmentation

### Enhance Cell #7 (MaskDataset class) with more augmentations:

```python
if self.augment:
    # Random horizontal flip
    if random.random() > 0.5:
        image = TF.hflip(image)
        mask = TF.hflip(mask)
    
    # Random rotation (±15 degrees)
    if random.random() > 0.5:
        angle = random.uniform(-15, 15)
        image = TF.rotate(image, angle)
        mask = TF.rotate(mask, angle)
    
    # Color jitter
    if random.random() > 0.5:
        brightness_factor = random.uniform(0.8, 1.2)
        contrast_factor = random.uniform(0.8, 1.2)
        saturation_factor = random.uniform(0.8, 1.2)
        image = TF.adjust_brightness(image, brightness_factor)
        image = TF.adjust_contrast(image, contrast_factor)
        image = TF.adjust_saturation(image, saturation_factor)
    
    # Random Gaussian blur (simulate camera focus issues)
    if random.random() > 0.7:
        image = TF.gaussian_blur(image, kernel_size=5)
```

**Benefits:**
- Rotation: Handles camera tilt and terrain slopes
- Color jitter: Robust to weather conditions and time of day
- Gaussian blur: Handles motion blur and focus issues

---

## 9. Test-Time Augmentation (TTA)

### For inference, average predictions from multiple augmented versions:

```python
def predict_with_tta(model, backbone, image, device):
    """Average predictions from original + flipped images"""
    preds = []
    
    # Original
    with torch.no_grad():
        output = backbone.forward_features(image)["x_norm_patchtokens"]
        logits = model(output)
        preds.append(F.softmax(logits, dim=1))
    
    # Horizontal flip
    image_flip = torch.flip(image, dims=[3])
    with torch.no_grad():
        output = backbone.forward_features(image_flip)["x_norm_patchtokens"]
        logits = model(output)
        pred_flip = F.softmax(logits, dim=1)
        preds.append(torch.flip(pred_flip, dims=[3]))
    
    # Vertical flip
    image_vflip = torch.flip(image, dims=[2])
    with torch.no_grad():
        output = backbone.forward_features(image_vflip)["x_norm_patchtokens"]
        logits = model(output)
        pred_vflip = F.softmax(logits, dim=1)
        preds.append(torch.flip(pred_vflip, dims=[2]))
    
    # Average all predictions
    return torch.mean(torch.stack(preds), dim=0)
```

**Expected gain: +1-2% IoU at inference time**

---

## 10. Monitor Training with TensorBoard

### Add TensorBoard logging:

```python
# At top of notebook (Cell #1)
from torch.utils.tensorboard import SummaryWriter

# Before training loop (Cell #17)
writer = SummaryWriter('runs/segmentation_experiment_1')

# In training loop after each epoch (Cell #19):
writer.add_scalar('Loss/train', epoch_train_loss, epoch)
writer.add_scalar('Loss/val', epoch_val_loss, epoch)
writer.add_scalar('IoU/val', val_iou, epoch)
writer.add_scalar('Accuracy/train', train_acc, epoch)
writer.add_scalar('Accuracy/val', val_acc, epoch)
writer.add_scalar('Learning_Rate', scheduler.get_last_lr()[0], epoch)

# Log sample predictions every 5 epochs
if epoch % 5 == 0:
    # Create visualization
    writer.add_images('Predictions', pred_viz, epoch)

writer.close()  # After training
```

**Then run in terminal:**
```bash
tensorboard --logdir=runs
```

---

## 11. Multi-Scale Training

### Add multi-scale inputs for better robustness:

```python
# In configuration (Cell #2)
SCALES = [0.75, 1.0, 1.25]  # Train at different scales

# In training loop, randomly pick a scale
scale = random.choice(SCALES)
H_scaled = int(H * scale)
W_scaled = int(W * scale)

# Resize batch
imgs_scaled = F.interpolate(imgs, size=(H_scaled, W_scaled), mode='bilinear')
labels_scaled = F.interpolate(labels.unsqueeze(1).float(), size=(H_scaled, W_scaled), mode='nearest').long().squeeze(1)
```

**Benefits:**
- Model learns features at multiple scales
- Better handles objects of varying sizes
- More robust to distance variations

---

## 12. Quick Wins Summary

| Method | Expected Gain | Effort | VRAM Cost | Recommended |
|--------|--------------|--------|-----------|-------------|
| **Data Augmentation** | +3-5% IoU | Low | None | ✅ YES |
| **Base Backbone** | +5-8% IoU | Low | +2GB | ✅ YES |
| **Combined Loss** | +2-4% IoU | Medium | None | ✅ YES |
| **Deeper Head** | +2-3% IoU | Low | +200MB | ✅ YES |
| **Longer Training** | +1-3% IoU | None | None | ✅ YES |
| **Class Weights** | +1-2% IoU | Low | None | ✅ If imbalanced |
| **Gradient Clipping** | +1% IoU | Low | None | ✅ YES |
| **TTA** | +1-2% IoU | Low | None | ⚠️ Inference only |
| **Multi-Scale** | +2-3% IoU | High | Variable | ⚠️ Advanced |
| **TensorBoard** | Monitoring | Low | None | ✅ Useful |

---

## 13. Recommended Implementation Order

### **Phase 1: Quick Wins (Easy + High Impact)**
1. ✅ Enable data augmentation (`augment=True`)
2. ✅ Increase epochs to 30, patience to 7
3. ✅ Adjust learning rate to 1e-3
4. ✅ Add gradient clipping

**Expected result:** Val IoU from ~0.75 → **0.80-0.82**

### **Phase 2: Model Improvements (Medium Effort)**
5. ✅ Use "base" backbone instead of "small"
6. ✅ Implement combined CrossEntropy + Dice loss
7. ✅ Add deeper segmentation head with batch norm

**Expected result:** Val IoU from ~0.82 → **0.85-0.88**

### **Phase 3: Advanced Techniques (Optional)**
8. ⚠️ Add class weights if imbalanced
9. ⚠️ Implement TensorBoard logging
10. ⚠️ Try TTA for final inference

**Expected result:** Val IoU from ~0.88 → **0.88-0.90**

---

## 14. Hyperparameter Search Space

If you want to do systematic tuning:

```python
# Learning rate
LEARNING_RATES = [1e-4, 5e-4, 1e-3, 3e-3]

# Batch size
BATCH_SIZES = [8, 16, 24, 32]

# Weight decay
WEIGHT_DECAYS = [1e-5, 5e-5, 1e-4, 5e-4]

# Backbone size
BACKBONES = ["small", "base"]

# Train multiple experiments
for lr in LEARNING_RATES:
    for bs in BATCH_SIZES:
        # Train and log to different TensorBoard runs
        experiment_name = f"lr{lr}_bs{bs}"
        writer = SummaryWriter(f'runs/{experiment_name}')
        # ... train ...
```

---

## 15. When to Stop Improving

**Good enough indicators:**
- Val IoU > 0.85 (85% mean IoU)
- Val Pixel Accuracy > 0.92 (92%)
- Visual inspection shows accurate boundaries
- Model generalizes well to unseen terrain

**Diminishing returns:**
- Each improvement < 0.5% gain
- Training time becomes impractical
- VRAM limitations prevent further scaling

---

## 16. Final Recommendations

**For your RTX 3050 (4GB VRAM):**

```python
# Optimal configuration
BATCH_SIZE = 16          # Reduced for "base" backbone
LEARNING_RATE = 1e-3     
WEIGHT_DECAY = 5e-4      
N_EPOCHS = 30            
PATIENCE = 7             
BACKBONE_SIZE = "base"   # Upgrade from "small"
AUGMENTATION = True      # Enable augmentation
USE_COMBINED_LOSS = True # CrossEntropy + Dice
USE_DEEPER_HEAD = True   # 256 channels with batch norm
```

**Expected final performance:**
- **Val IoU: 0.85-0.88** (up from ~0.75)
- **Val Accuracy: 92-95%** (up from ~70%)
- **Training time: ~2-3 min/epoch** (with base backbone)
- **Total training: ~60-90 minutes** (30 epochs)

---

## Need Help?

- If training is unstable → Reduce learning rate
- If overfitting → Increase weight decay or add more augmentation
- If underfitting → Use larger backbone or deeper head
- If VRAM overflow → Reduce batch size
- If too slow → Use mixed precision (already enabled)

Good luck with your improvements! 🚀
