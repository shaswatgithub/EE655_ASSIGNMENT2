import cv2
import mediapipe as mp
import numpy as np
import os
from datetime import datetime

mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

class BlinkCounter:
    def __init__(self):
        self.left_blinks = 0
        self.right_blinks = 0
        self.left_prev = 1
        self.right_prev = 1
        self.left_closing = False
        self.right_closing = False
        self.frame_count = 0
        self.last_frame = None
        self.output_dir = "blink_output"
        os.makedirs(self.output_dir, exist_ok=True)
    
    def eye_aspect_ratio(self, eye_points):
        A = np.linalg.norm(eye_points[1] - eye_points[5])
        B = np.linalg.norm(eye_points[2] - eye_points[4])
        C = np.linalg.norm(eye_points[0] - eye_points[3])
        return (A + B) / (2.0 * C)
    
    def process_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video: {video_path}")
            return
        
        print(f"Processing video: {video_path}")
        
        with mp_face_mesh.FaceMesh(min_detection_confidence=0.5, 
                                   min_tracking_confidence=0.5) as face_mesh:
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                self.frame_count += 1
                self.last_frame = frame.copy()   # Save last frame
                
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb)
                
                if results.multi_face_landmarks:
                    landmarks = results.multi_face_landmarks[0].landmark
                    h, w = frame.shape[:2]
                    
                    left_pts = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in LEFT_EYE])
                    right_pts = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in RIGHT_EYE])
                    
                    left_ear = self.eye_aspect_ratio(left_pts)
                    right_ear = self.eye_aspect_ratio(right_pts)
                    
                    curr_left = 1 if left_ear > 0.25 else 0
                    curr_right = 1 if right_ear > 0.25 else 0
                    
                    # Left eye blink
                    if self.left_prev == 1 and curr_left == 0:
                        self.left_closing = True
                    if self.left_closing and curr_left == 1:
                        self.left_blinks += 1
                        self.left_closing = False
                    
                    # Right eye blink
                    if self.right_prev == 1 and curr_right == 0:
                        self.right_closing = True
                    if self.right_closing and curr_right == 1:
                        self.right_blinks += 1
                        self.right_closing = False
                    
                    self.left_prev = curr_left
                    self.right_prev = curr_right
                    
                    # Draw landmarks
                    for pt in left_pts.astype(int):
                        cv2.circle(frame, tuple(pt), 2, (0, 255, 0), -1)
                    for pt in right_pts.astype(int):
                        cv2.circle(frame, tuple(pt), 2, (0, 255, 0), -1)
                
                # Draw current counts on live frame
                cv2.putText(frame, f"Left Blinks: {self.left_blinks}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                cv2.putText(frame, f"Right Blinks: {self.right_blinks}", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                
                cv2.imshow("Blink Detection", frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        # ================== SAVE FINAL SCREENSHOT ==================
        cap.release()
        cv2.destroyAllWindows()
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if self.last_frame is not None:
            # Draw final counts clearly on the last frame
            final_frame = self.last_frame.copy()
            cv2.putText(final_frame, f"FINAL RESULT", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.putText(final_frame, f"Left Eye Blinks : {self.left_blinks}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.putText(final_frame, f"Right Eye Blinks: {self.right_blinks}", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.putText(final_frame, f"Total Blinks    : {self.left_blinks + self.right_blinks}", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            
            screenshot_path = os.path.join(self.output_dir, f"blink_final_screenshot_{timestamp}.jpg")
            cv2.imwrite(screenshot_path, final_frame)
            print(f"✅ Final screenshot saved: {screenshot_path}")
        
        # Print summary
        print("\n" + "="*60)
        print("BLINK DETECTION COMPLETED")
        print("="*60)
        print(f"Left Eye Blinks  : {self.left_blinks}")
        print(f"Right Eye Blinks : {self.right_blinks}")
        print(f"Total Blinks     : {self.left_blinks + self.right_blinks}")
        print(f"Output Folder    : {self.output_dir}/")
        print("="*60)


# ================== RUN THE CODE ==================
if __name__ == "__main__":
    detector = BlinkCounter()
    video_path = "/home/shaswat22/python/blink.mp4"   # Change if needed
    detector.process_video(video_path)