"""
Sentinel — Satellite Image Preprocessing Pipeline
Includes Cloud Masking (FMask), Dark Object Subtraction (DOS) Atmospheric Correction,
Band Normalization, and Tile Slicing with NMS Reconstruction.
"""

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

class SatellitePreprocessor:
    def __init__(self, tile_size=512, overlap=64):
        self.tile_size = tile_size
        self.overlap = overlap

    def fmask_cloud_removal(self, image_np, threshold=0.85):
        """
        Simulates FMask cloud detection algorithm by identifying high-reflectance,
        low-temperature spectral signatures (bright white cloud masses).
        Replaces clouds with zeroed out masks or interpolated background.
        """
        if len(image_np.shape) == 3 and image_np.shape[2] >= 3:
            if HAS_CV2:
                gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
            else:
                gray = np.mean(image_np[:, :, :3], axis=2).astype(np.uint8)
        else:
            gray = image_np

        cloud_mask = gray > (threshold * 255 if gray.dtype == np.uint8 else threshold)
        cleaned_img = image_np.copy()
        cleaned_img[cloud_mask] = 0
        return cleaned_img, cloud_mask

    def dark_object_subtraction(self, image_np):
        """
        Applies Dark Object Subtraction (DOS) atmospheric correction.
        Subtractions atmospheric path radiance estimated from dark pixels (1st percentile).
        """
        corrected = np.zeros_like(image_np, dtype=np.float32)
        if len(image_np.shape) == 3:
            for c in range(image_np.shape[2]):
                dark_val = np.percentile(image_np[:, :, c], 1)
                corrected[:, :, c] = np.clip(image_np[:, :, c] - dark_val, 0, None)
        else:
            dark_val = np.percentile(image_np, 1)
            corrected = np.clip(image_np - dark_val, 0, None)
        return corrected

    def normalize_bands(self, image_np):
        """
        Min-Max normalization to standard range [0, 1] or [0, 255] uint8.
        """
        img_min = image_np.min()
        img_max = image_np.max()
        if img_max - img_min == 0:
            return image_np
        norm = (image_np - img_min) / (img_max - img_min)
        return (norm * 255).astype(np.uint8)

    def slice_into_tiles(self, image_np):
        """
        Slices large satellite geotiff/raster into overlapping patches (e.g. 512x512).
        Returns list of patch arrays along with top-left pixel offsets.
        """
        h, w = image_np.shape[:2]
        stride = self.tile_size - self.overlap
        tiles = []

        for y in range(0, h, stride):
            for x in range(0, w, stride):
                y_end = min(y + self.tile_size, h)
                x_end = min(x + self.tile_size, w)

                y_start = max(0, y_end - self.tile_size)
                x_start = max(0, x_end - self.tile_size)

                patch = image_np[y_start:y_end, x_start:x_end]
                tiles.append({
                    "patch": patch,
                    "offset_x": x_start,
                    "offset_y": y_start,
                    "width": x_end - x_start,
                    "height": y_end - y_start
                })
        return tiles

    def merge_tile_detections(self, tile_detections, iou_threshold=0.45):
        """
        Merges bounding box detections across overlapping tiles using Non-Maximum Suppression (NMS).
        """
        if not tile_detections:
            return []

        boxes = []
        scores = []
        labels = []

        for det in tile_detections:
            gx1 = det["bbox"][0] + det["offset_x"]
            gy1 = det["bbox"][1] + det["offset_y"]
            gx2 = det["bbox"][2] + det["offset_x"]
            gy2 = det["bbox"][3] + det["offset_y"]

            boxes.append([gx1, gy1, gx2, gy2])
            scores.append(det["confidence"])
            labels.append(det["class_name"])

        boxes = np.array(boxes, dtype=np.float32)
        scores = np.array(scores, dtype=np.float32)

        if HAS_CV2:
            indices = cv2.dnn.NMSBoxes(
                bboxes=[[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes],
                scores=scores.tolist(),
                score_threshold=0.25,
                nms_threshold=iou_threshold
            )
            merged_results = []
            if len(indices) > 0:
                for idx in indices.flatten():
                    merged_results.append({
                        "bbox": boxes[idx].tolist(),
                        "confidence": float(scores[idx]),
                        "class_name": labels[idx]
                    })
            return merged_results
        else:
            # Fallback simple threshold filter
            merged_results = []
            for b, s, l in zip(boxes, scores, labels):
                if s >= 0.25:
                    merged_results.append({
                        "bbox": b.tolist(),
                        "confidence": float(s),
                        "class_name": l
                    })
            return merged_results

if __name__ == "__main__":
    preprocessor = SatellitePreprocessor(tile_size=512, overlap=64)
    dummy_img = np.random.randint(0, 255, (2048, 2048, 3), dtype=np.uint8)
    
    dos_img = preprocessor.dark_object_subtraction(dummy_img)
    norm_img = preprocessor.normalize_bands(dos_img)
    tiles = preprocessor.slice_into_tiles(norm_img)
    
    print(f"✅ Sliced 2048x2048 image into {len(tiles)} overlapping 512x512 tiles.")
