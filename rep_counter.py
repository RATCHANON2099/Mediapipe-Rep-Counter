import cv2
import mediapipe as mp
import numpy as np

# A helper function to calculate the angle between three points
def calculate_angle(a, b, c):
    a = np.array(a)  # First point
    b = np.array(b)  # Mid point
    c = np.array(c)  # End point

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(np.degrees(radians))

    if angle > 180.0:
        angle = 360 - angle

    return angle

# --- Main Program ---
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# For webcam input:
cap = cv2.VideoCapture(0)

# Counter variables
counter = 0 
stage = "down"


## Setup mediapipe instance
with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Recolor image to RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Flip image horizontally for a mirror-like effect
        image = cv2.flip(image, 1)

        image.flags.writeable = False
        
        # Make detection
        results = pose.process(image)
    
        # Recolor back to BGR
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Extract landmarks
        try:
            landmarks = results.pose_landmarks.landmark
            
            # Since the image is flipped, "LEFT" landmarks correspond to the user's right side
            # Get coordinates for the arm on the USER'S RIGHT side (MediaPipe's LEFT)
            hip_right_user = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            shoulder_right_user = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            elbow_right_user = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]

            # Get coordinates for the arm on the USER'S LEFT side (MediaPipe's RIGHT)
            hip_left_user = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
            shoulder_left_user = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
            elbow_left_user = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
            
            # Calculate angle of the shoulders
            angle_left = calculate_angle(hip_left_user, shoulder_left_user, elbow_left_user)
            angle_right = calculate_angle(hip_right_user, shoulder_right_user, elbow_right_user)
            
            # Visualize angles
            cv2.putText(image, str(int(angle_left)), 
                        tuple(np.multiply(shoulder_left_user, [640, 480]).astype(int)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(image, str(int(angle_right)), 
                        tuple(np.multiply(shoulder_right_user, [640, 480]).astype(int)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

            # --- Master Rep counter logic (State Machine) ---
            # Condition 1: Both arms are fully up. This takes precedence.
            if angle_left > 160 and angle_right > 160:
                stage = "up_both"
            # Condition 2: One arm is fully up. Checked only if Condition 1 is false.
            elif angle_left > 160:
                stage = "up_left"
            elif angle_right > 160:
                stage = "up_right"

            # Now, check for the down movement to count
            # Count when BOTH arms go down
            if stage == "up_both" and angle_left < 30 and angle_right < 30:
                counter += 1
                stage = "down"
                print(f"Total Reps: {counter}")

            # Count when ONLY LEFT arm goes down (while right is still up)
            elif stage == "up_left" and angle_left < 30:
                counter += 1
                stage = "down"
                print(f"Total Reps: {counter}")

            # Count when ONLY RIGHT arm goes down (while left is still up)
            elif stage == "up_right" and angle_right < 30:
                counter += 1
                stage = "down"
                print(f"Total Reps: {counter}")

        except:
            pass
        
        # Render counter and stage
        # Setup status box
        cv2.rectangle(image, (0,0), (225,73), (245,117,16), -1)
        
        # Rep data
        cv2.putText(image, 'REPS', (15,12), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
        cv2.putText(image, str(counter), 
                        (10,60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 2, cv2.LINE_AA)
        
        # Stage data
        cv2.putText(image, 'STAGE', (65,12), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
        cv2.putText(image, str(stage), 
                        (60,60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 2, cv2.LINE_AA)
        
        # Render detections
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                 mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2), 
                                 mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2) 
                                 )
        
        cv2.imshow('Mediapipe Feed', image)

        if cv2.waitKey(10) & 0xFF == ord('e'):
            break

    cap.release()
    cv2.destroyAllWindows()