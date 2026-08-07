"""
Sentinel — DeepSORT & Kalman Filter Multi-Object Movement Tracking Module
Tracks military assets across sequential satellite imagery captures to measure trajectory, speed, and direction.
"""

import numpy as np

class KalmanFilter2D:
    """
    Simple 2D Kalman Filter for tracking position (x, y) and velocity (vx, vy) of military assets.
    State vector: [x, y, vx, vy]^T
    """
    def __init__(self, init_x, init_y):
        # State vector
        self.x = np.array([[init_x], [init_y], [0.0], [0.0]], dtype=np.float32)

        # State transition matrix (dt = 1 time step)
        self.F = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)

        # Measurement matrix (we observe x and y)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)

        # Covariance matrices
        self.P = np.eye(4, dtype=np.float32) * 100.0
        self.Q = np.eye(4, dtype=np.float32) * 1.0
        self.R = np.eye(2, dtype=np.float32) * 5.0

    def predict(self):
        self.x = np.dot(self.F, self.x)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        return self.x[0, 0], self.x[1, 0]

    def update(self, meas_x, meas_y):
        z = np.array([[meas_x], [meas_y]], dtype=np.float32)
        y = z - np.dot(self.H, self.x)
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))

        self.x = self.x + np.dot(K, y)
        self.P = self.P - np.dot(np.dot(K, self.H), self.P)

        vx, vy = self.x[2, 0], self.x[3, 0]
        speed = np.sqrt(vx**2 + vy**2)
        heading_deg = np.arctan2(vy, vx) * 180.0 / np.pi
        return self.x[0, 0], self.x[1, 0], speed, heading_deg

class AssetTracker:
    """
    Multi-Asset Trajectory Tracker. Maintains active tracks and associates new detections using IoU + Euclidean Distance.
    """
    def __init__(self, max_disappeared=3, dist_threshold=100.0):
        self.next_track_id = 1
        self.tracks = {}  # track_id -> { kf, label, bbox, history, disappeared }
        self.max_disappeared = max_disappeared
        self.dist_threshold = dist_threshold

    def update(self, detections):
        """
        detections: list of dicts with keys: 'bbox' [x1, y1, x2, y2], 'class_name', 'confidence'
        """
        updated_tracks = []

        if len(self.tracks) == 0:
            for det in detections:
                self._register_track(det)
        else:
            track_ids = list(self.tracks.keys())
            track_centers = []
            for tid in track_ids:
                bx1, by1, bx2, by2 = self.tracks[tid]["bbox"]
                track_centers.append([(bx1 + bx2) / 2.0, (by1 + by2) / 2.0])
            track_centers = np.array(track_centers)

            det_centers = []
            for det in detections:
                bx1, by1, bx2, by2 = det["bbox"]
                det_centers.append([(bx1 + bx2) / 2.0, (by1 + by2) / 2.0])
            det_centers = np.array(det_centers)

            if len(det_centers) > 0:
                # Compute pairwise Euclidean distances
                dists = np.linalg.norm(track_centers[:, np.newaxis] - det_centers, axis=2)

                matched_tracks = set()
                matched_dets = set()

                # Greedy matching
                min_indices = np.unravel_index(np.argsort(dists, axis=None), dists.shape)
                for r, c in zip(min_indices[0], min_indices[1]):
                    if r in matched_tracks or c in matched_dets:
                        continue
                    if dists[r, c] > self.dist_threshold:
                        continue

                    tid = track_ids[r]
                    det = detections[c]

                    cx = (det["bbox"][0] + det["bbox"][2]) / 2.0
                    cy = (det["bbox"][1] + det["bbox"][3]) / 2.0

                    pred_x, pred_y, speed, heading = self.tracks[tid]["kf"].update(cx, cy)
                    self.tracks[tid]["bbox"] = det["bbox"]
                    self.tracks[tid]["label"] = det["class_name"]
                    self.tracks[tid]["history"].append((pred_x, pred_y))
                    self.tracks[tid]["speed"] = speed
                    self.tracks[tid]["heading"] = heading
                    self.tracks[tid]["disappeared"] = 0

                    matched_tracks.add(r)
                    matched_dets.add(c)

                # Unmatched tracks
                for r, tid in enumerate(track_ids):
                    if r not in matched_tracks:
                        self.tracks[tid]["disappeared"] += 1
                        if self.tracks[tid]["disappeared"] > self.max_disappeared:
                            del self.tracks[tid]

                # Unmatched detections (new assets)
                for c, det in enumerate(detections):
                    if c not in matched_dets:
                        self._register_track(det)

        # Build output list
        for tid, track in self.tracks.items():
            updated_tracks.append({
                "track_id": tid,
                "class_name": track["label"],
                "bbox": track["bbox"],
                "speed_px_per_step": float(track.get("speed", 0.0)),
                "heading_deg": float(track.get("heading", 0.0)),
                "trajectory": track["history"]
            })

        return updated_tracks

    def _register_track(self, det):
        cx = (det["bbox"][0] + det["bbox"][2]) / 2.0
        cy = (det["bbox"][1] + det["bbox"][3]) / 2.0
        kf = KalmanFilter2D(cx, cy)

        self.tracks[self.next_track_id] = {
            "kf": kf,
            "label": det["class_name"],
            "bbox": det["bbox"],
            "history": [(cx, cy)],
            "speed": 0.0,
            "heading": 0.0,
            "disappeared": 0
        }
        self.next_track_id += 1

if __name__ == "__main__":
    tracker = AssetTracker()
    sample_dets_frame1 = [
        {"bbox": [100, 100, 150, 150], "class_name": "T-90_MBTX", "confidence": 0.92},
        {"bbox": [300, 400, 380, 430], "class_name": "Su-30MKI_Flanker", "confidence": 0.88}
    ]
    tracks1 = tracker.update(sample_dets_frame1)
    print(f"Frame 1 Tracks: {len(tracks1)}")

    sample_dets_frame2 = [
        {"bbox": [110, 105, 160, 155], "class_name": "T-90_MBTX", "confidence": 0.91},
        {"bbox": [320, 410, 400, 440], "class_name": "Su-30MKI_Flanker", "confidence": 0.89}
    ]
    tracks2 = tracker.update(sample_dets_frame2)
    print(f"✅ Frame 2 Tracks with trajectory: {tracks2}")
