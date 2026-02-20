import cv2
import os
import numpy as np
from src.smart_qc import SmartQC

# --- CONFIGURATION ---
INPUT_FOLDER = "/home/abhinav/Documents/VisionGuardPro/test/qc_boxcheck/raw"
OUTPUT_FOLDER = "/home/abhinav/Documents/VisionGuardPro/test/qc_boxcheck/output"
REPORT_HEIGHT = 600

def create_dashboard(height, results):
    """
    Draws the Production-Grade Dashboard based on the SmartQC results dictionary.
    """
    sidebar_w = 380
    dash = np.zeros((height, sidebar_w, 3), dtype=np.uint8)
    
    # 1. HEADER
    cv2.rectangle(dash, (0, 0), (sidebar_w, 80), (40, 40, 40), -1)
    cv2.putText(dash, "VISION GUARD QC", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(dash, "Automated Box Audit", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # 2. SYSTEM MODE (Standalone vs Reference)
    mode = results.get("mode", "UNKNOWN")
    mode_col = (255, 200, 0) if "REFERENCE" in mode else (150, 150, 150)
    cv2.putText(dash, f"MODE: {mode}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, mode_col, 1)

    # 3. VERDICT BOX
    verdict = results["verdict"]
    score = results["score"]
    found = results["found"]

    v_col = (0, 255, 0) if verdict == "PASS" else (0, 0, 255)
    if not found: v_col = (100, 100, 100)
    
    cv2.rectangle(dash, (20, 130), (sidebar_w-20, 210), v_col, -1)
    
    # Centered Verdict Text
    text = "NO BOX" if not found else f"{verdict} ({score}/100)"
    font_scale = 1.0 if len(text) < 15 else 0.8
    ts = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
    tx = int((sidebar_w - ts[0]) / 2)
    cv2.putText(dash, text, (tx, 180), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

    # 4. PHYSICAL CHECKS (The "Why")
    y = 260
    cv2.putText(dash, "PHYSICAL METRICS:", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    
    if found:
        details = results["details"]
        
        # Display each metric (Solidity, Defects, Ref Match)
        metrics = [
            ("Solidity (Shape)", details["Solidity"]),
            ("Surface Defects", details["Defects"]),
            ("Ref Similarity", details["Ref Match"])
        ]
        
        for label, val in metrics:
            y += 45
            # Label
            cv2.putText(dash, label, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
            
            # Value (Right Aligned)
            vs = cv2.getTextSize(val, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            vx = sidebar_w - 30 - vs[0]
            
            # Color Logic
            val_col = (255, 255, 255)
            if "Defects" in label:
                # Green if low defects, Red if high
                try:
                    num = float(val.strip('%'))
                    val_col = (0, 255, 0) if num < 1.5 else (0, 0, 255)
                except: pass
            
            cv2.putText(dash, val, (vx, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, val_col, 2)
            # Separator line
            cv2.line(dash, (30, y+10), (sidebar_w-30, y+10), (60, 60, 60), 1)

    return dash

def main():
    print("[INIT] Starting Smart QC...")
    qc = SmartQC()

    if not os.path.exists(INPUT_FOLDER): 
        print(f"[ERROR] Input folder not found: {INPUT_FOLDER}")
        return
    if not os.path.exists(OUTPUT_FOLDER): os.makedirs(OUTPUT_FOLDER)

    images = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    print(f"[INFO] Processing {len(images)} images...")

    for img_name in images:
        img_path = os.path.join(INPUT_FOLDER, img_name)
        frame = cv2.imread(img_path)
        if frame is None: continue

        # --- RUN INSPECTION ---
        # Returns dictionary 'results' and the annotated 'processed_frame'
        results, processed_frame = qc.inspect(frame)

        # RESIZE FOR DISPLAY
        h, w = processed_frame.shape[:2]
        scale = REPORT_HEIGHT / h
        new_w = int(w * scale)
        resized_frame = cv2.resize(processed_frame, (new_w, REPORT_HEIGHT))

        # CREATE DASHBOARD
        dashboard = create_dashboard(REPORT_HEIGHT, results)
        
        # STACK & SAVE
        final_output = np.hstack((resized_frame, dashboard))
        save_path = os.path.join(OUTPUT_FOLDER, "smart_" + img_name)
        cv2.imwrite(save_path, final_output)
        
        print(f"-> {img_name}: {results['verdict']} (Score: {results['score']})")

    print(f"\n[DONE] Check '{OUTPUT_FOLDER}'.")

if __name__ == "__main__":
    main()