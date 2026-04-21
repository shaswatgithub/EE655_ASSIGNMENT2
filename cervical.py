import cv2
import mediapipe as mp
import numpy as np
import math

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

class CervicalDystoniaDetector:
    def __init__(self):
        self.normal_threshold = 12.0      # degrees
        self.abnormal_threshold = 20.0    # degrees
    
    def get_neck_tilt_angle(self, nose, shoulder_mid):
        """Returns tilt angle in degrees. 0° when head is perfectly straight."""
        # Neck vector: from shoulder midpoint UP to nose
        neck_vec = nose - shoulder_mid
        
        # Normalize the vector
        magnitude = np.linalg.norm(neck_vec)
        if magnitude == 0:
            return 0.0
        
        # Angle with vertical axis (0, -1) because y increases downward in image
        # We use dot product with vertical vector (0, 1) since y is downward
        vertical = np.array([0, 1])                    # downward direction in image
        
        # Cosine of angle between neck vector and vertical
        cos_theta = np.dot(neck_vec, vertical) / (magnitude * np.linalg.norm(vertical))
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        
        angle = math.degrees(math.acos(cos_theta))
        
        # Since we want deviation from straight (0°), we take the smallest angle
        tilt_angle = min(angle, 180 - angle)
        return tilt_angle
    
    def process_video(self, video_path=0):
        cap = cv2.VideoCapture(video_path)
        
        with mp_pose.Pose(min_detection_confidence=0.5, 
                         min_tracking_confidence=0.5) as pose:
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = pose.process(rgb_frame)
                
                if results.pose_landmarks:
                    lm = results.pose_landmarks.landmark
                    h, w = frame.shape[:2]
                    
                    # Key points in pixels
                    nose = np.array([lm[0].x * w, lm[0].y * h])
                    l_shoulder = np.array([lm[11].x * w, lm[11].y * h])
                    r_shoulder = np.array([lm[12].x * w, lm[12].y * h])
                    
                    shoulder_mid = (l_shoulder + r_shoulder) / 2
                    
                    # Calculate tilt angle (should be near 0° when straight)
                    tilt_angle = self.get_neck_tilt_angle(nose, shoulder_mid)
                    
                    # Supporting features
                    shoulder_asym = abs(l_shoulder[1] - r_shoulder[1])
                    rotation_ratio = np.linalg.norm(nose - l_shoulder) / np.linalg.norm(nose - r_shoulder)
                    
                    # Status logic
                    if tilt_angle < self.normal_threshold:
                        status = "NORMAL (Straight Head)"
                        color = (0, 255, 0)
                    elif tilt_angle < self.abnormal_threshold:
                        status = "MILD TILT"
                        color = (0, 255, 255)
                    else:
                        status = "ABNORMAL - CERVICAL DYSTONIA LIKELY"
                        color = (0, 0, 255)
                    
                    # Draw landmarks
                    mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                    
                    # Display on screen
                    cv2.putText(frame, f"Neck Tilt Angle: {tilt_angle:.1f}°", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    cv2.putText(frame, f"Status: {status}", 
                               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
                    cv2.putText(frame, f"Shoulder Asym: {shoulder_asym:.1f}px", 
                               (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
                    cv2.putText(frame, f"Rotation Ratio: {rotation_ratio:.2f}", 
                               (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
                
                cv2.imshow("Cervical Dystonia Detection", frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        cap.release()
        cv2.destroyAllWindows()


# ================== RUN ==================
if __name__ == "__main__":
    detector = CervicalDystoniaDetector()
    print("Cervical Dystonia Detector Started")
    print("When head is straight → Angle should be close to 0°")
    detector.process_video(0)        # Use 0 for webcam, or "video.mp4" for file