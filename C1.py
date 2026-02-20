import cv2
import numpy as np
import mediapipe as mp

# Initialize MediaPipe Hands and Drawing utilities
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.8, min_tracking_confidence=0.8)

# Initialize the canvas and color options
canvas = None
prev_x, prev_y = None, None
color = (255, 0, 0)  # Default color (Blue)
thickness = 5
colors = {"Blue": (255, 0, 0), "Green": (0, 255, 0), "Red": (0, 0, 255), "Yellow": (0, 255, 255)}

# Create buttons for UI
def create_buttons(frame):
    cv2.rectangle(frame, (10, 10), (90, 60), (200, 200, 200), -1)  # Clear button
    cv2.putText(frame, "CLEAR", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # Color buttons
    cv2.rectangle(frame, (100, 10), (170, 60), colors["Blue"], -1)
    cv2.rectangle(frame, (180, 10), (250, 60), colors["Green"], -1)
    cv2.rectangle(frame, (260, 10), (330, 60), colors["Red"], -1)
    cv2.rectangle(frame, (340, 10), (410, 60), colors["Yellow"], -1)

    # Add text
    cv2.putText(frame, "BLUE", (105, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, "GREEN", (185, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, "RED", (275, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, "YELLOW", (345, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

# Start capturing video
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame for a mirrored view
    frame = cv2.flip(frame, 1)

    # Initialize the canvas if it hasn't been created
    if canvas is None:
        canvas = np.zeros_like(frame)

    # Draw UI buttons
    create_buttons(frame)

    # Convert the frame to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Get the fingertip (Landmark 8)
            index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            x = int(index_finger_tip.x * frame.shape[1])
            y = int(index_finger_tip.y * frame.shape[0])

            # Check if the fingertip is over a button
            if 10 < x < 90 and 10 < y < 60:  # Clear button
                canvas = np.zeros_like(frame)

            elif 100 < x < 170 and 10 < y < 60:  # Blue button
                color = colors["Blue"]
            elif 180 < x < 250 and 10 < y < 60:  # Green button
                color = colors["Green"]
            elif 260 < x < 330 and 10 < y < 60:  # Red button
                color = colors["Red"]
            elif 340 < x < 410 and 10 < y < 60:  # Yellow button
                color = colors["Yellow"]

            # Draw on the canvas
            if prev_x is not None and prev_y is not None:
                cv2.line(canvas, (prev_x, prev_y), (x, y), color, thickness)

            prev_x, prev_y = x, y
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    else:
        prev_x, prev_y = None, None

    # Combine canvas with the frame
    combined = cv2.add(frame, canvas)

    # Display the result
    cv2.imshow("Paint", combined)

    # Break the loop on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
