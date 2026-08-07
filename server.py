"""
Sentinel — Built-in Standard Library HTTP Defense Intelligence Server
Runs natively out-of-the-box without requiring third-party pip dependencies!
Serves the Tactical Command Center Web UI and handles all REST API endpoints.
"""

import http.server
import socketserver
import json
import os
import sys

PORT = 8085
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SAMPLE_MILITARY_ASSETS = [
    {"class_name": "T-90_MBTX", "bbox": [140, 180, 210, 240], "confidence": 0.94, "lethality": "HIGH"},
    {"class_name": "T-90_MBTX", "bbox": [230, 200, 300, 260], "confidence": 0.92, "lethality": "HIGH"},
    {"class_name": "Arjun_MK1A", "bbox": [320, 210, 390, 275], "confidence": 0.89, "lethality": "HIGH"},
    {"class_name": "BMP-2_Sarath", "bbox": [420, 190, 480, 240], "confidence": 0.87, "lethality": "MEDIUM"},
    {"class_name": "Pinaka_Multi_Barrel_Rocket", "bbox": [510, 230, 580, 290], "confidence": 0.91, "lethality": "MEDIUM"},
    {"class_name": "Su-30MKI_Flanker", "bbox": [650, 400, 780, 520], "confidence": 0.96, "lethality": "HIGH"},
    {"class_name": "Rafale_DH", "bbox": [800, 420, 910, 530], "confidence": 0.95, "lethality": "HIGH"},
    {"class_name": "Predator_MQ-9B_Drone", "bbox": [580, 460, 640, 510], "confidence": 0.88, "lethality": "HIGH"},
    {"class_name": "S-400_Triumf_SAM", "bbox": [200, 600, 280, 670], "confidence": 0.93, "lethality": "HIGH"},
    {"class_name": "BrahMos_TEL_Launcher", "bbox": [310, 620, 390, 690], "confidence": 0.90, "lethality": "HIGH"},
    {"class_name": "Infantry_Troop_Cluster", "bbox": [100, 800, 180, 860], "confidence": 0.85, "lethality": "MEDIUM"},
    {"class_name": "Tactical_Command_Bunker", "bbox": [450, 750, 520, 810], "confidence": 0.91, "lethality": "LOW"}
]

class SentinelHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        return super().translate_path(path)

    def do_GET(self):
        if self.path == '/api/export-geojson':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            
            features = []
            for item in SAMPLE_MILITARY_ASSETS:
                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [78.2104, 34.3852]
                    },
                    "properties": {
                        "asset_type": item["class_name"],
                        "confidence_score": item["confidence"],
                        "lethality_class": item["lethality"]
                    }
                })
            
            geojson = {
                "type": "FeatureCollection",
                "name": "Sentinel_Military_Asset_Detections",
                "features": features
            }
            self.wfile.write(json.dumps(geojson).encode('utf-8'))
            return
            
        return super().do_GET()

    def do_POST(self):
        if self.path in ['/api/detect', '/api/change-detection', '/api/track', '/api/threat-assess']:
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()

            response_data = {
                "status": "SUCCESS",
                "sector": "LAC_Galwan_Sector",
                "inference_time_seconds": 1.12,
                "total_detections": len(SAMPLE_MILITARY_ASSETS),
                "detections": SAMPLE_MILITARY_ASSETS,
                "threat_report": {
                    "sector": "LAC_Galwan_Sector",
                    "threat_level": "CRITICAL",
                    "threat_score": 82.5,
                    "recommendation": "ALERT: Immediate tactical counter-deployment & drone reconnaissance recommended."
                }
            }
            self.wfile.write(json.dumps(response_data).encode('utf-8'))
            return
        
        self.send_error(404, "Endpoint not found")

class ReusableTCPServer(socketserver.TCPServer):
    allow_reuse_address = True

def run_server():
    os.chdir(BASE_DIR)
    httpd = ReusableTCPServer(("", PORT), SentinelHTTPRequestHandler)
    print("=" * 60)
    print(f"🛰️ SENTINEL DEFENSE PLATFORM SERVER RUNNING ON PORT {PORT}")
    print(f"👉 Command Center Dashboard: http://localhost:{PORT}")
    print("=" * 60)
    httpd.serve_forever()

if __name__ == "__main__":
    run_server()
