import cv2
import mediapipe as mp
import face_recognition
import os
import numpy as np
import csv
import random
import time
from datetime import datetime

# --- QUOTE REPOSITORY ---
POSITIVE_QUOTES = [
    "Safety is not an accident.",
    "The best safety device is a careful worker.",
    "Work smart, stay safe.",
    "Your family is waiting for you at home.",
    "Safety brings first aid to the uninjured.",
    "Tomorrow is your reward for working safely today.",
    "Zero accidents is the only acceptable goal.",
    "Quality means doing it right when no one is looking.",
    "Success starts with safety.",
    "Be alert, don't get hurt."
]

class AttendanceManager:
    def __init__(self, filename="attendance_log.csv"):
        self.filename = filename
        self.headers = ["ID", "Name", "Time", "Event", "Status"]
        self._init_csv()
        self.last_seen = {}
        self.cooldown = 30 

    def _init_csv(self):
        if not os.path.exists(self.filename):
            with open(self.filename, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(self.headers)

    def log_attendance(self, user_id, name):
        now = datetime.now()
        if name in self.last_seen:
            last_time, last_event = self.last_seen[name]
            elapsed = (now - last_time).total_seconds()
            if elapsed < self.cooldown:
                return last_event, last_time.strftime("%H:%M:%S")
            new_event = "EXIT" if last_event == "ENTRY" else "ENTRY"
        else:
            new_event = "ENTRY"

        with open(self.filename, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([user_id, name, now.strftime("%Y-%m-%d %H:%M:%S"), new_event, "PPE_OK"])
            
        self.last_seen[name] = (now, new_event)
        return new_event, now.strftime("%H:%M:%S")

class VisionGuardUltimate:
    def __init__(self, reference_folder="reference_images", employee_db="employee_db"):
        print("[INIT] VisionGuard Ultimate UI Loading...")
        
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False, model_complexity=1, 
            min_detection_confidence=0.7, min_tracking_confidence=0.7
        )
        
        self.reference_shapes = [] 
        self.known_face_encodings = []
        self.known_face_names = []
        self.attendance = AttendanceManager()
        
        # UI State
        self.daily_quote = random.choice(POSITIVE_QUOTES)
        self.fps_start_time = time.time()
        self.fps_frames = 0
        self.fps = 0
        
        self.load_reference_shapes(reference_folder)
        self.load_employee_faces(employee_db)

    def load_reference_shapes(self, folder):
        if not os.path.exists(folder): os.makedirs(folder)
        for filename in os.listdir(folder):
            path = os.path.join(folder, filename)
            img = cv2.imread(path)
            if img is not None:
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                mask = self.get_safety_color_mask(hsv, mode="helmet") # Use loose mask for reference
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    self.reference_shapes.append(max(contours, key=cv2.contourArea))

    def load_employee_faces(self, folder):
        if not os.path.exists(folder): os.makedirs(folder)
        for filename in os.listdir(folder):
            if filename.endswith((".jpg", ".png")):
                path = os.path.join(folder, filename)
                img = face_recognition.load_image_file(path)
                try:
                    encoding = face_recognition.face_encodings(img)[0]
                    name_id = os.path.splitext(filename)[0] 
                    self.known_face_encodings.append(encoding)
                    self.known_face_names.append(name_id)
                except IndexError: pass

    def get_safety_color_mask(self, hsv_img, mode="general"):
        """
        UPDATED: Two modes.
        'general/helmet': Includes white, wider orange range (for hard hats).
        'vest': STRICT Fluorescent checks only. No white (avoids walls), No brown.
        """
        if mode == "vest":
            # STRICT NEON LOGIC
            # Yellow: Saturation must be > 100 to kill tan/beige
            m_yel = cv2.inRange(hsv_img, (20, 100, 100), (35, 255, 255))
            # Orange: Saturation > 120 to kill brown
            m_org = cv2.inRange(hsv_img, (5, 120, 120), (20, 255, 255))
            return m_yel | m_org
        else:
            # LOOSE LOGIC (For Hard Hats)
            m_yel = cv2.inRange(hsv_img, (15, 80, 80), (40, 255, 255))
            m_org = cv2.inRange(hsv_img, (5, 80, 80), (15, 255, 255))
            m_wht = cv2.inRange(hsv_img, (0, 0, 180), (180, 60, 255))
            return m_yel | m_org | m_wht

    def get_helmet_roi(self, frame, landmarks):
        h, w, _ = frame.shape
        nose = landmarks[0]
        left_eye = landmarks[5]
        right_eye = landmarks[2]
        
        eye_y = (left_eye.y + right_eye.y) / 2
        face_unit = abs(nose.y - eye_y) * h 
        eye_dist = abs(left_eye.x - right_eye.x) * w
        
        cx = int(nose.x * w) - 3 
        box_w = int(eye_dist * 3.5)
        y_top = int((eye_y * h) - (face_unit * 5.5))
        y_bot = int((eye_y * h) - (face_unit * 0.5)) 
        
        x1, x2 = max(0, int(cx - box_w/2)), min(w, int(cx + box_w/2))
        y_top, y_bot = max(0, y_top), min(h, y_bot)
        
        if (x2-x1) < 20 or (y_bot-y_top) < 20: return None
        return (x1, y_top, x2, y_bot)

    def check_helmet_shape(self, frame, box):
        if box is None: return False
        x1, y1, x2, y2 = box
        roi = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Helmets can be white, so use the loose mask
        mask = self.get_safety_color_mask(hsv, mode="helmet")
        
        kernel = np.ones((3,3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return False
        candidate = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(candidate)
        roi_area = (x2-x1)*(y2-y1)
        if area < (roi_area * 0.15): return False 
        
        best_score = 100.0
        for ref in self.reference_shapes:
            score = cv2.matchShapes(ref, candidate, 1, 0.0)
            if score < best_score: best_score = score
        _,_,w,h = cv2.boundingRect(candidate)
        aspect = float(w)/h
        return best_score < 0.35 and aspect > 0.8

    def check_vest(self, frame, landmarks):
        """
        UPDATED: Compound Classifier.
        1. Checks for STRICT Neon Colors (No Brown/White).
        2. Checks for REFLECTIVE STRIPS (Horizontal/Achromatic).
        """
        h, w, _ = frame.shape
        x_pts = [landmarks[11].x, landmarks[12].x, landmarks[23].x, landmarks[24].x]
        y_pts = [landmarks[11].y, landmarks[12].y, landmarks[23].y, landmarks[24].y]
        x1, x2 = int(min(x_pts)*w - 20), int(max(x_pts)*w + 20)
        y1, y2 = int(min(y_pts)*h), int(max(y_pts)*h)
        x1, x2, y1, y2 = max(0, x1), min(w, x2), max(0, y1), min(h, y2)
        
        if x2-x1 < 10 or y2-y1 < 10: return False, (0,0,0,0)
        
        roi = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # --- CHECK 1: NEON COLOR ---
        # Using "vest" mode (No White/Walls, No Brown)
        mask_color = self.get_safety_color_mask(hsv, mode="vest")
        color_ratio = cv2.countNonZero(mask_color) / ((x2-x1)*(y2-y1))

        # --- CHECK 2: REFLECTIVE STRIPS ---
        # Achromatic (Low Saturation) + Bright (High Value)
        # S:0-30, V:140-255
        mask_strip = cv2.inRange(hsv, (0, 0, 140), (180, 40, 255))
        
        # Structural Element: Wide and Short (Horizontal Bar)
        # This erases random noise points but keeps lines
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 2))
        mask_strip_clean = cv2.morphologyEx(mask_strip, cv2.MORPH_OPEN, kernel_h)
        
        strip_ratio = cv2.countNonZero(mask_strip_clean) / ((x2-x1)*(y2-y1))

        # --- DEBUG DRAWING (Optional: Visualize detection on ROI) ---
        # contours, _ = cv2.findContours(mask_strip_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # cv2.drawContours(roi, contours, -1, (255, 0, 0), 1)

        # --- FINAL DECISION ---
        # Must have >10% Neon Color AND >1.5% Strip pixels
        is_vest = (color_ratio > 0.10) and (strip_ratio > 0.015)
        
        return is_vest, (x1, y1, x2, y2)

    def draw_glass_panel(self, img, x, y, w, h, color=(0,0,0), alpha=0.6):
        """Draws a semi-transparent 'glass' panel."""
        img_h, img_w, _ = img.shape
        if x < 0: x = 0
        if y < 0: y = 0
        if x+w > img_w: w = img_w - x
        if y+h > img_h: h = img_h - y
        
        if w <= 0 or h <= 0: return

        sub_img = img[y:y+h, x:x+w]
        white_rect = np.full(sub_img.shape, color, dtype=np.uint8)
        res = cv2.addWeighted(sub_img, 1-alpha, white_rect, alpha, 1.0)
        img[y:y+h, x:x+w] = res

    def draw_dashboard(self, frame, user_data, ppe, event_info):
        h, w, _ = frame.shape
        
        # 1. Expand Canvas
        SIDEBAR_W = 400
        canvas = np.zeros((h, w + SIDEBAR_W, 3), dtype=np.uint8)
        canvas[0:h, 0:w] = frame 
        
        # 2. Sidebar Background
        canvas[0:h, w:] = (25, 25, 30) 
        
        # 3. Glass Overlays
        self.draw_glass_panel(canvas, 0, 0, w, 60, (0,0,0), 0.7)
        self.draw_glass_panel(canvas, 0, h-50, w, 50, (0,0,0), 0.7)

        # 4. Header Info
        now = datetime.now()
        dt_str = now.strftime("%A, %d %B %Y | %H:%M:%S")
        cv2.putText(canvas, dt_str, (20, 38), cv2.FONT_HERSHEY_DUPLEX, 0.6, (200, 200, 200), 1)
        
        fps_col = (0, 255, 0) if self.fps > 15 else (0, 0, 255)
        cv2.putText(canvas, f"FPS: {self.fps:.1f}", (w - 120, 38), cv2.FONT_HERSHEY_DUPLEX, 0.6, fps_col, 1)

        # 5. Bottom Quote
        quote_font = cv2.FONT_HERSHEY_COMPLEX | cv2.FONT_ITALIC
        cv2.putText(canvas, f"Tip: \"{self.daily_quote}\"", (20, h-18), quote_font, 0.5, (255, 255, 255), 1)

        # 6. Sidebar UI
        sx = w + 20 
        sy = 50      
        
        cv2.putText(canvas, "VISIONGUARD", (sx, sy), cv2.FONT_HERSHEY_TRIPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(canvas, "AI SAFETY SYSTEM", (sx, sy+25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        sy += 60
        cv2.line(canvas, (w, sy), (w+SIDEBAR_W, sy), (60,60,60), 1)
        sy += 40
        
        name = user_data.get("name", "Unknown")
        
        if name == "Unknown":
            self.draw_glass_panel(canvas, w+10, sy, SIDEBAR_W-20, 150, (0, 0, 50), 0.5) 
            cv2.putText(canvas, "UNREGISTERED", (sx+20, sy+40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(canvas, "Please visit Admin", (sx+20, sy+80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            sy += 180
        else:
            parts = name.split('_')
            u_id = parts[0] if len(parts) > 0 else "--"
            u_name = parts[1] if len(parts) > 1 else name
            
            self.draw_glass_panel(canvas, w+10, sy, SIDEBAR_W-20, 120, (50, 50, 50), 0.5)
            cv2.putText(canvas, u_name, (sx+10, sy+40), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(canvas, f"ID: {u_id}", (sx+10, sy+80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
            sy += 160
            
            cv2.putText(canvas, "SAFETY CHECKS", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150,150,150), 1)
            sy += 20
            
            # Helmet Row
            h_col = (0, 255, 0) if ppe["helmet"] else (0, 0, 255)
            h_icon = "[ OK ]" if ppe["helmet"] else "[ X ]"
            cv2.putText(canvas, "Hard Hat", (sx, sy+30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)
            cv2.putText(canvas, h_icon, (w+SIDEBAR_W-100, sy+30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, h_col, 2)
            
            # Vest Row
            v_col = (0, 255, 0) if ppe["vest"] else (0, 0, 255)
            v_icon = "[ OK ]" if ppe["vest"] else "[ X ]"
            cv2.putText(canvas, "Safety Vest", (sx, sy+70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)
            cv2.putText(canvas, v_icon, (w+SIDEBAR_W-100, sy+70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, v_col, 2)
            sy += 100
            
            # --- STATUS & INSTRUCTIONS ---
            if ppe["helmet"] and ppe["vest"]:
                # ACCESS GRANTED
                self.draw_glass_panel(canvas, w, h-120, SIDEBAR_W, 120, (0, 100, 0), 0.8) 
                cv2.putText(canvas, "ACCESS GRANTED", (sx+30, h-70), cv2.FONT_HERSHEY_TRIPLEX, 0.8, (255,255,255), 2)
                if event_info:
                    cv2.putText(canvas, f"Logged: {event_info[1]}", (sx+50, h-40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,255,200), 1)
            else:
                # ACCESS DENIED
                self.draw_glass_panel(canvas, w, h-120, SIDEBAR_W, 120, (0, 0, 150), 0.9) 
                cv2.putText(canvas, "ACCESS DENIED", (sx+40, h-80), cv2.FONT_HERSHEY_TRIPLEX, 0.8, (255,255,255), 2)
                
                # --- DYNAMIC INSTRUCTION MESSAGE ---
                msg = "WEAR ALL PPE & RETRY" # Default
                if not ppe["helmet"] and ppe["vest"]:
                    msg = "PLEASE WEAR HARD HAT"
                elif ppe["helmet"] and not ppe["vest"]:
                    msg = "PLEASE WEAR VEST"
                
                cv2.putText(canvas, msg, (sx+10, h-40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return canvas

    def run(self, source):
        cap = cv2.VideoCapture(source)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            self.fps_frames += 1
            if time.time() - self.fps_start_time > 1:
                self.fps = self.fps_frames / (time.time() - self.fps_start_time)
                self.fps_frames = 0
                self.fps_start_time = time.time()
            
            frame = cv2.resize(frame, (800, 600))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            locs = face_recognition.face_locations(rgb)
            encs = face_recognition.face_encodings(rgb, locs)
            user_data = {"name": "Unknown"}
            is_known = False
            
            for enc in encs:
                matches = face_recognition.compare_faces(self.known_face_encodings, enc, tolerance=0.50)
                if True in matches:
                    idx = matches.index(True)
                    user_data = {"name": self.known_face_names[idx]}
                    is_known = True
            
            ppe = {"helmet": False, "vest": False}
            event_info = None
            
            if is_known:
                results = self.pose.process(rgb)
                if results.pose_landmarks:
                    lms = results.pose_landmarks.landmark
                    h_box = self.get_helmet_roi(frame, lms)
                    ppe["helmet"] = self.check_helmet_shape(frame, h_box)
                    ppe["vest"], v_box = self.check_vest(frame, lms)
                    
                    if h_box:
                        c = (0, 255, 0) if ppe["helmet"] else (0, 0, 255)
                        cv2.rectangle(frame, (h_box[0], h_box[1]), (h_box[2], h_box[3]), c, 2)
                        cv2.rectangle(frame, (h_box[0], h_box[1]-20), (h_box[0]+100, h_box[1]), c, -1)
                        cv2.putText(frame, "HELMET", (h_box[0]+5, h_box[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

                    c = (0, 255, 0) if ppe["vest"] else (0, 0, 255)
                    cv2.rectangle(frame, (v_box[0], v_box[1]), (v_box[2], v_box[3]), c, 2)
                    
                    if ppe["helmet"] and ppe["vest"]:
                        parts = user_data["name"].split('_')
                        u_id = parts[0] if len(parts) > 0 else "UNK"
                        event_info = self.attendance.log_attendance(u_id, user_data["name"])

            final_frame = self.draw_dashboard(frame, user_data, ppe, event_info)
            cv2.imshow("VisionGuard Ultimate", final_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
            
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = VisionGuardUltimate()
    # Update this path to your file
    app.run("/home/abhinav/Documents/VisionGuardPro/test/ppe_test/test12.mp4")