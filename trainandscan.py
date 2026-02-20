import cv2
import numpy as np
import os

# --- CONFIG ---
DATA_DIR = '/home/abhinav/Documents/VisionGuardPro/test/gatekeeper/scan_data'
VIDEO_PATH = '/home/abhinav/Documents/VisionGuardPro/test/gatekeeper/scan_data/golden.mp4'
OUTPUT_PATH = '/home/abhinav/Documents/VisionGuardPro/test/gatekeeper/scan_data/outputgolden.mp4'
MATCH_THRESHOLD = 15  # Minimum unique points to consider it a bottle
STABILITY_FRAMES = 8 # Must be seen for this many frames to 'VERIFY'

class FinalAuditor:
    def __init__(self):
        self.sift = cv2.SIFT_create()
        self.flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
        self.master_descriptors = []
        self.load_templates()

    def load_templates(self):
        print("[INFO] Loading Master Signatures from Annotations...")
        for file in os.listdir(DATA_DIR):
            if file.lower().endswith(('.jpg', '.jpeg')):
                img = cv2.imread(os.path.join(DATA_DIR, file), 0)
                txt = os.path.splitext(os.path.join(DATA_DIR, file))[0] + ".txt"
                if os.path.exists(txt):
                    x, y, w, h = map(int, open(txt).read().split())
                    crop = img[y:y+h, x:x+w]
                    _, des = self.sift.detectAndCompute(crop, None)
                    if des is not None: self.master_descriptors.append(des)

    def scan_roi(self, roi):
        if len(roi.shape) > 2: roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Apply CLAHE to ROI to fight the silver glare before matching
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        roi = clahe.apply(roi)
        
        _, des_roi = self.sift.detectAndCompute(roi, None)
        if des_roi is None or len(des_roi) < 2: return 0

        best_score = 0
        for des_master in self.master_descriptors:
            matches = self.flann.knnMatch(des_master, des_roi, k=2)
            good = [m for m, n in matches if m.distance < 0.7 * n.distance]
            best_score = max(best_score, len(good))
        return best_score

def run_production():
    auditor = FinalAuditor()
    cap = cv2.VideoCapture(VIDEO_PATH)
    w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
    out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w + 350, h))

    # Persistence Tracking
    verified_buffer = 0
    total_detected = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # Red ROI strictly defined
        ry, rx, rh, rw = int(h/6), int(w/8), int(2*h/3), int(w/3)
        roi = frame[ry:ry+rh, rx:rx+rw]
        
        score = auditor.scan_roi(roi)
        
        # LOGIC: Only increment buffer if strong match is INSIDE the box
        if score >= MATCH_THRESHOLD:
            verified_buffer = min(verified_buffer + 1, STABILITY_FRAMES + 5)
        else:
            verified_buffer = max(verified_buffer - 2, 0) # Quick drop-off

        is_verified = verified_buffer >= STABILITY_FRAMES
        
        # --- DASHBOARD RENDERING ---
        sidebar = np.zeros((h, 350, 3), dtype=np.uint8)
        color = (0, 255, 0) if is_verified else (0, 0, 255)
        
        cv2.putText(sidebar, "VISION GUARD v11", (20, 40), 2, 0.8, (255,255,255), 2)
        cv2.putText(sidebar, f"AUDIT: {'PASS' if is_verified else 'WAITING'}", (20, 110), 2, 0.7, color, 2)
        
        # Detailed Diagnostics for your Presentation
        id_text = "OBJECT: SILVER BOTTLE" if is_verified else "OBJECT: SCANNING..."
        cv2.putText(sidebar, id_text, (20, 180), 2, 0.5, (255, 255, 255), 1)
        cv2.putText(sidebar, f"POINT DENSITY: {score}", (20, 230), 2, 0.5, (150,150,150), 1)
        
        # Progress bar for the buffer (Industrial Look)
        bar_w = int((verified_buffer / STABILITY_FRAMES) * 200) if verified_buffer <= STABILITY_FRAMES else 200
        cv2.rectangle(sidebar, (20, 260), (220, 280), (50, 50, 50), -1)
        cv2.rectangle(sidebar, (20, 260), (20 + bar_w, 280), color, -1)

        cv2.rectangle(frame, (rx, ry), (rx+rw, ry+rh), color, 3)
        out.write(np.hstack((frame, sidebar)))

    cap.release()
    out.release()
    print(f"[SUCCESS] Final stable audit saved to {OUTPUT_PATH}")

run_production()