"""
Sentinel — Siamese U-Net Change Detection Module
Detects structural and asset changes between multi-temporal satellite passes (T1 Pre vs T2 Post).
Flagging new military deployments, moved equipment, or destroyed infrastructure.
"""

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

if HAS_TORCH:
    class ConvBlock(nn.Module):
        def __init__(self, in_channels, out_channels):
            super(ConvBlock, self).__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )

        def forward(self, x):
            return self.conv(x)

    class SiameseUNetChangeDetector(nn.Module):
        """
        Siamese U-Net Architecture for Satellite Change Detection.
        Extracts shared feature representations from Image T1 and Image T2,
        then computes absolute feature differences to output pixel-wise change masks.
        """
        def __init__(self, in_channels=3, out_channels=1):
            super(SiameseUNetChangeDetector, self).__init__()

            self.enc1 = ConvBlock(in_channels, 64)
            self.pool1 = nn.MaxPool2d(2)

            self.enc2 = ConvBlock(64, 128)
            self.pool2 = nn.MaxPool2d(2)

            self.enc3 = ConvBlock(128, 256)
            self.pool3 = nn.MaxPool2d(2)

            self.bottleneck = ConvBlock(256, 512)

            self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
            self.dec3 = ConvBlock(512, 256)

            self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
            self.dec2 = ConvBlock(256, 128)

            self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
            self.dec1 = ConvBlock(128, 64)

            self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)
            self.sigmoid = nn.Sigmoid()

        def forward_encoder(self, x):
            e1 = self.enc1(x)
            p1 = self.pool1(e1)

            e2 = self.enc2(p1)
            p2 = self.pool2(e2)

            e3 = self.enc3(p2)
            p3 = self.pool3(e3)

            b = self.bottleneck(p3)
            return e1, e2, e3, b

        def forward(self, t1_img, t2_img):
            e1_1, e2_1, e3_1, b_1 = self.forward_encoder(t1_img)
            e1_2, e2_2, e3_2, b_2 = self.forward_encoder(t2_img)

            b_diff = torch.abs(b_1 - b_2)
            e3_diff = torch.abs(e3_1 - e3_2)
            e2_diff = torch.abs(e2_1 - e2_2)
            e1_diff = torch.abs(e1_1 - e1_2)

            d3 = self.up3(b_diff)
            d3 = torch.cat([d3, e3_diff], dim=1)
            d3 = self.dec3(d3)

            d2 = self.up2(d3)
            d2 = torch.cat([d2, e2_diff], dim=1)
            d2 = self.dec2(d2)

            d1 = self.up1(d2)
            d1 = torch.cat([d1, e1_diff], dim=1)
            d1 = self.dec1(d1)

            out = self.final_conv(d1)
            return self.sigmoid(out)

def compute_pixel_difference(img_t1_np, img_t2_np, threshold=0.25):
    """
    Fast CPU/Numpy Fallback Change Detection using Absolute Difference.
    """
    if img_t1_np.shape != img_t2_np.shape:
        try:
            import cv2
            img_t2_np = cv2.resize(img_t2_np, (img_t1_np.shape[1], img_t1_np.shape[0]))
        except ImportError:
            pass

    diff = np.abs(img_t1_np.astype(np.float32) - img_t2_np.astype(np.float32))
    if len(diff.shape) == 3:
        diff = np.mean(diff, axis=2)

    diff_norm = diff / 255.0
    change_mask = (diff_norm > threshold).astype(np.uint8) * 255

    changed_pixels = np.count_nonzero(change_mask)
    total_pixels = change_mask.size
    change_ratio = (changed_pixels / total_pixels) * 100.0

    return change_mask, change_ratio

if __name__ == "__main__":
    if HAS_TORCH:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SiameseUNetChangeDetector().to(device)
        t1 = torch.randn(2, 3, 256, 256).to(device)
        t2 = torch.randn(2, 3, 256, 256).to(device)
        output = model(t1, t2)
        print(f"✅ Siamese U-Net Change Detector output shape: {output.shape}")
    else:
        print("ℹ️ PyTorch not present in environment, running CPU numpy difference test.")
        mask, ratio = compute_pixel_difference(np.zeros((100, 100, 3)), np.ones((100, 100, 3)) * 255)
        print(f"✅ Pixel Difference Change Ratio: {ratio:.2f}%")
