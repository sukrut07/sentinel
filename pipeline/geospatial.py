"""
Sentinel — Geospatial Analysis & Coordinate Transformer Module
Converts pixel coordinates on satellite rasters into precise real-world WGS84 Geodetic coordinates (Latitude/Longitude).
Exports detected military assets as standardized GeoJSON Feature Collections.
"""

import json

class GeospatialTransformer:
    def __init__(self, bounds_latlon=None):
        """
        bounds_latlon: dict with keys {'top_left': [lat, lon], 'bottom_right': [lat, lon]}
        Default fallback anchors to border region (e.g., Eastern Ladakh / Galwan Sector).
        """
        if bounds_latlon is None:
            # Default reference sector: Eastern Ladakh (LAC Sector)
            self.top_left = [34.4500, 78.1500]      # Lat, Lon
            self.bottom_right = [34.3000, 78.3500]  # Lat, Lon
        else:
            self.top_left = bounds_latlon["top_left"]
            self.bottom_right = bounds_latlon["bottom_right"]

    def pixel_to_latlon(self, pixel_x, pixel_y, img_width, img_height):
        """
        Affine linear interpolation mapping pixel coordinates to (Lat, Lon).
        """
        lat_top, lon_left = self.top_left
        lat_bottom, lon_right = self.bottom_right

        lon = lon_left + (pixel_x / float(img_width)) * (lon_right - lon_left)
        lat = lat_top - (pixel_y / float(img_height)) * (lat_top - lat_bottom)

        return round(lat, 6), round(lon, 6)

    def georeference_detections(self, detections, img_width=1024, img_height=1024):
        """
        Converts bounding box detections [x1, y1, x2, y2] into geospatial features with lat/lon centroids.
        """
        geo_features = []
        for det in detections:
            bbox = det["bbox"]
            cx = (bbox[0] + bbox[2]) / 2.0
            cy = (bbox[1] + bbox[3]) / 2.0

            lat, lon = self.pixel_to_latlon(cx, cy, img_width, img_height)

            # Bounding polygon corners
            lat1, lon1 = self.pixel_to_latlon(bbox[0], bbox[1], img_width, img_height)
            lat2, lon2 = self.pixel_to_latlon(bbox[2], bbox[3], img_width, img_height)

            geo_features.append({
                "class_name": det["class_name"],
                "confidence": det.get("confidence", 1.0),
                "lat": lat,
                "lon": lon,
                "bbox_geo": [
                    [lon1, lat1],
                    [lon2, lat1],
                    [lon2, lat2],
                    [lon1, lat2],
                    [lon1, lat1]
                ]
            })
        return geo_features

    def export_to_geojson(self, geo_features):
        """
        Formats list of georeferenced features into standard GeoJSON string.
        """
        features = []
        for gf in geo_features:
            feature = {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [gf["lon"], gf["lat"]]
                },
                "properties": {
                    "asset_type": gf["class_name"],
                    "confidence_score": round(gf["confidence"], 4),
                    "latitude": gf["lat"],
                    "longitude": gf["lon"],
                    "timestamp_utc": "2026-08-08T00:00:00Z"
                }
            }
            features.append(feature)

        geojson_obj = {
            "type": "FeatureCollection",
            "name": "Sentinel_Military_Asset_Detections",
            "features": features
        }
        return json.dumps(geojson_obj, indent=2)

if __name__ == "__main__":
    geo = GeospatialTransformer()
    sample_dets = [
        {"bbox": [120, 200, 180, 250], "class_name": "T-90_MBTX", "confidence": 0.95},
        {"bbox": [500, 600, 580, 650], "class_name": "Su-30MKI_Flanker", "confidence": 0.91}
    ]
    g_dets = geo.georeference_detections(sample_dets, 1024, 1024)
    geojson_str = geo.export_to_geojson(g_dets)
    print("✅ GeoJSON Export Generated successfully:")
    print(geojson_str[:300] + "...\n")
