import cv2
import mediapipe as mp
import math
import numpy as np
import os

def main():
    # Initialize MediaPipe Hands
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    
    # Setup Hands model
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Initialize Webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Gesture Recognition Started.")
    print("Press '1' for Finger Counter (Level 1)")
    print("Press '2' for Volume Control (Level 2)")
    print("Press 'q' to exit.")

    mode = 1 # 1: Finger Counter, 2: Volume Control

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture image.")
            break

        # Preprocessing
        # 1. Flip the image horizontally for a later selfie-view display
        frame = cv2.flip(frame, 1)
        
        # 2. Convert the BGR image to RGB before processing
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the image and find hands
        results = hands.process(rgb_frame)

        # Display Mode Info
        mode_text = "Mode: Finger Counter (Level 1)" if mode == 1 else "Mode: Volume Control (Level 2)"
        cv2.putText(frame, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, "Press '1' or '2' to switch", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # Draw the hand annotations on the image
        if results.multi_hand_landmarks:
            hand_counts = {} # Store counts for 'Left' and 'Right'

            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Get handedness (Left or Right)
                handedness = results.multi_handedness[idx].classification[0].label
                
                mp_drawing.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    mp_hands.HAND_CONNECTIONS
                )
                
                # --- Level 1: Finger Counter Logic ---
                if mode == 1:
                    finger_tips = [4, 8, 12, 16, 20]
                    finger_pips = [3, 6, 10, 14, 18] # 3 is IP for thumb
                    
                    up_count = 0
                    
                    # 1. Thumb (Tip 4, IP 3) - Use X-axis based on handedness
                    thumb_tip = hand_landmarks.landmark[4]
                    thumb_ip = hand_landmarks.landmark[3]
                    
                    if handedness == 'Right':
                        if thumb_tip.x < thumb_ip.x:
                            up_count += 1
                    else: # Left
                        if thumb_tip.x > thumb_ip.x:
                            up_count += 1

                    # 2. Other Fingers (Index, Middle, Ring, Pinky) - Use Y-axis
                    for i in range(1, 5):
                        tip = finger_tips[i]
                        pip = finger_pips[i]
                        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
                            up_count += 1
                    
                    # Store count
                    hand_counts[handedness] = up_count

            # Display the counts at fixed positions (Level 1)
            if mode == 1:
                y_pos = 100
                for hand_label in ['Left', 'Right']:
                    if hand_label in hand_counts:
                        text = f'{hand_label}: {hand_counts[hand_label]}'
                        cv2.putText(frame, text, (50, y_pos), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5)
                        y_pos += 80 # Move down for the next line

            # --- Level 2: Virtual Volume Control Logic ---
            if mode == 2:
                # Check if we have a hand (using the first detected hand for simplicity for now)
                if results.multi_hand_landmarks:
                    # Use the first hand detected for volume control
                    hand_landmarks = results.multi_hand_landmarks[0]
                    
                    # Get coordinates for Thumb Tip (4) and Index Tip (8)
                    x1, y1 = int(hand_landmarks.landmark[4].x * frame.shape[1]), int(hand_landmarks.landmark[4].y * frame.shape[0])
                    x2, y2 = int(hand_landmarks.landmark[8].x * frame.shape[1]), int(hand_landmarks.landmark[8].y * frame.shape[0])
                    
                    # Calculate center point
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    
                    # Draw circles at tips
                    cv2.circle(frame, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
                    cv2.circle(frame, (x2, y2), 15, (255, 0, 255), cv2.FILLED)
                    
                    # Calculate distance
                    length = math.hypot(x2 - x1, y2 - y1)
                    
                    # Map distance to volume (Range: 50 to 300 pixels -> 0 to 100 volume)
                    vol = np.interp(length, [50, 300], [0, 100])
                    
                    # Pinky Lock Logic
                    # Check if Pinky is Up (Adjust Mode) or Down (Locked Mode)
                    # Pinky Tip (20) vs Pinky PIP (18)
                    pinky_tip = hand_landmarks.landmark[20]
                    pinky_pip = hand_landmarks.landmark[18]
                    
                    # Y-axis increases downwards. Tip < PIP means finger is UP.
                    if pinky_tip.y < pinky_pip.y:
                        # Adjust Mode
                        # Green color scheme
                        line_color = (0, 255, 0) 
                        cv2.circle(frame, (cx, cy), 15, line_color, cv2.FILLED)
                        cv2.line(frame, (x1, y1), (x2, y2), line_color, 3)
                        
                        # Control System Volume
                        os.system(f"osascript -e 'set volume output volume {int(vol)}'")
                        
                        cv2.putText(frame, f'Vol: {int(vol)}%', (50, 450), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, line_color, 3)
                        cv2.putText(frame, 'Adjusting', (50, 400), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, line_color, 3)
                    else:
                        # Locked Mode
                        # Red color scheme
                        line_color = (0, 0, 255)
                        cv2.circle(frame, (cx, cy), 15, line_color, cv2.FILLED)
                        cv2.line(frame, (x1, y1), (x2, y2), line_color, 3)
                        
                        # Do NOT update system volume
                        
                        cv2.putText(frame, f'Vol: {int(vol)}%', (50, 450), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, line_color, 3)
                        cv2.putText(frame, 'Locked', (50, 400), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, line_color, 3)

        # Display the resulting frame
        cv2.imshow('Gesture Recognition', frame)

        # Key Handling
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('1'):
            mode = 1
        elif key == ord('2'):
            mode = 2

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()
