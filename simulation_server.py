"""
Simulation Video Web Server (No Dependencies)
Uses Python's built-in http.server module
"""

import http.server
import socketserver
import os
import webbrowser
import threading

PORT = 5000
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.join(SCRIPT_DIR, 'simulation_output')

HTML_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Navigation Simulation - DINOv2 Segmentation</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
            min-height: 100vh;
            color: #fff;
            padding: 20px;
        }
        .container { max-width: 1200px; margin: 0 auto; }
        header { text-align: center; padding: 30px 0; }
        h1 {
            font-size: 2.5rem;
            background: linear-gradient(90deg, #00d4ff, #7c3aed);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 10px;
        }
        .subtitle { color: #a0a0a0; font-size: 1.1rem; }
        .video-container {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 20px;
            padding: 20px;
            margin: 30px 0;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        video { width: 100%; border-radius: 12px; display: block; }
        .legend {
            display: flex;
            justify-content: center;
            gap: 40px;
            margin-top: 25px;
            flex-wrap: wrap;
        }
        .legend-item { display: flex; align-items: center; gap: 10px; }
        .legend-color {
            width: 24px; height: 24px;
            border-radius: 6px;
            border: 2px solid rgba(255, 255, 255, 0.3);
        }
        .navigable { background-color: #00ff00; }
        .caution { background-color: #ffa500; }
        .obstacle { background-color: #ff0000; }
        .info-panel {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-top: 30px;
        }
        .info-card {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 15px;
            padding: 20px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        .info-card h3 { color: #00d4ff; margin-bottom: 15px; font-size: 1.1rem; }
        .info-card ul { list-style: none; }
        .info-card li { padding: 5px 0; color: #c0c0c0; font-size: 0.95rem; }
        .info-card li::before { content: "•"; color: #7c3aed; margin-right: 10px; }
        .controls { text-align: center; margin-top: 20px; }
        .btn {
            background: linear-gradient(90deg, #00d4ff, #7c3aed);
            border: none;
            padding: 12px 30px;
            border-radius: 25px;
            color: white;
            font-size: 1rem;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
            margin: 5px;
        }
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(124, 58, 237, 0.4);
        }
        footer { text-align: center; padding: 30px; color: #606060; font-size: 0.9rem; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Offroad Navigation Simulation</h1>
            <p class="subtitle">DINOv2 + ConvNeXt Segmentation Model</p>
        </header>
        
        <div class="video-container">
            <video id="simVideo" controls autoplay loop>
                <source src="/simulation_output/model_navigation_simulation.mp4" type="video/mp4">
                Your browser does not support the video tag.
            </video>
            
            <div class="legend">
                <div class="legend-item">
                    <div class="legend-color navigable"></div>
                    <span>Navigable Terrain</span>
                </div>
                <div class="legend-item">
                    <div class="legend-color caution"></div>
                    <span>Proceed with Caution</span>
                </div>
                <div class="legend-item">
                    <div class="legend-color obstacle"></div>
                    <span>Obstacle / Non-navigable</span>
                </div>
            </div>
            
            <div class="controls">
                <button class="btn" onclick="document.getElementById('simVideo').playbackRate = 0.5">0.5x</button>
                <button class="btn" onclick="document.getElementById('simVideo').playbackRate = 1">1x</button>
                <button class="btn" onclick="document.getElementById('simVideo').playbackRate = 2">2x</button>
            </div>
        </div>
        
        <div class="info-panel">
            <div class="info-card">
                <h3>Navigable Classes</h3>
                <ul>
                    <li>Dry Grass</li>
                    <li>Ground Clutter</li>
                    <li>Landscape</li>
                </ul>
            </div>
            <div class="info-card">
                <h3>Caution Classes</h3>
                <ul>
                    <li>Lush Bushes</li>
                    <li>Dry Bushes</li>
                </ul>
            </div>
            <div class="info-card">
                <h3>Non-navigable Classes</h3>
                <ul>
                    <li>Trees</li>
                    <li>Logs</li>
                    <li>Rocks</li>
                    <li>Sky</li>
                    <li>Background</li>
                </ul>
            </div>
            <div class="info-card">
                <h3>Model Details</h3>
                <ul>
                    <li>Backbone: DINOv2 ViT-Small</li>
                    <li>Head: ConvNeXt-style</li>
                    <li>Classes: 10</li>
                    <li>Resolution: 476 x 266</li>
                </ul>
            </div>
        </div>
        
        <footer>
            Offroad Terrain Segmentation - Powered by DINOv2
        </footer>
    </div>
</body>
</html>"""


class SimulationHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=SCRIPT_DIR, **kwargs)
    
    def do_GET(self):
        if self.path == '/' or self.path == '/index.html':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(HTML_CONTENT.encode())
        else:
            super().do_GET()
    
    def log_message(self, format, *args):
        print(f"[{self.log_date_time_string()}] {args[0]}")


def open_browser():
    webbrowser.open(f'http://localhost:{PORT}')


if __name__ == '__main__':
    print("=" * 50)
    print("Navigation Simulation Server")
    print("=" * 50)
    print(f"Serving from: {SCRIPT_DIR}")
    print(f"\nStarting server at http://localhost:{PORT}")
    print("Press Ctrl+C to stop the server\n")
    
    # Open browser after a short delay
    threading.Timer(1.5, open_browser).start()
    
    with socketserver.TCPServer(("", PORT), SimulationHandler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")
