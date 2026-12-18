import cv2
import mediapipe as mp
import random
import os
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"

def load_images(images):
    #hold the images
    loaded = []

    #return empty
    if not os.path.exists(images):
        print("path does not exist")
        return loaded

    if os.path.isfile(images):
        img = cv2.imread(images)
        if img is not None:
            loaded.append(img) #add it to the list
        return loaded
    
    for filename in os.listdir(images):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.jfif')):
            img = cv2.imread(os.path.join(images, filename)) #decode the image and store it in 'img'
            if img is not None:
                loaded.append(img)
                
    return loaded

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "face_landmarker.task")

#pass the images through the function
yawn = load_images(os.path.join(BASE_DIR, "images", "yawn.jfif"))
closed = load_images(os.path.join(BASE_DIR, "images", "closed.jfif"))


"""
replacing mp.solutions.face_mesh,
creates more accurate detections
"""
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
landmarker = vision.FaceLandmarker.create_from_options(options)

#measure the distance between any two points passed into it
def distance(p1, p2):
    return ((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2) ** 0.5

#measure how open the eye is, calculating the eyelid
def eyes_open(landmarks, top_idx, bottom_idx, left_idx, right_idx):
    #gets the points from the tops, bottoms, lefts and rights of the eyelids
    vertical = distance(landmarks[top_idx], landmarks[bottom_idx])
    horizontal = distance(landmarks[left_idx], landmarks[right_idx])

    if horizontal > 0:
        return vertical / horizontal
    return 0.0

def check_yawn(landmarks):
    #measures the width of the mouth
    vertical = distance(landmarks[13], landmarks[14])
    horizontal = distance(landmarks[78], landmarks[308])

    if horizontal > 0:
        return vertical / horizontal
    return 0.0

#start webcam
cap = cv2.VideoCapture(0) #flow of the camera
current_state = None #detecting status ("closed" or "yawn")
display_img = None
#can be changed based on the sensitivity
CLOSED_THRESHOLD = 0.2
YAWN_THRESHOLD = 0.55
start_time = time.monotonic()
last_timestamp_ms = -1

"""
evaluates whats happens
success: Boolean is True when it gets a frame
frame: Array for the current moment
"""
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    #mirror frame horizontally for mp
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) #opencv captures bgr, mp needs rgb
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    timestamp_ms = int((time.monotonic() - start_time) * 1000)
    if timestamp_ms <= last_timestamp_ms:
        timestamp_ms = last_timestamp_ms + 1
    last_timestamp_ms = timestamp_ms

    results = landmarker.detect_for_video(mp_image, timestamp_ms)

    new_state = "neutral" #default state
    eye_ratio = 0
    mouth_ratio = 0

    if results.face_landmarks:
        landmarks = results.face_landmarks[0]

        #values based on mp's fixed ids
        left_eye = eyes_open(landmarks, 159, 145, 33, 133)
        right_eye = eyes_open(landmarks, 386, 374, 362, 263)
        eye_ratio = (left_eye + right_eye) / 2
        mouth_ratio = check_yawn(landmarks)

        #check using threshold
        if eye_ratio < CLOSED_THRESHOLD:
            new_state = "closed"
        elif mouth_ratio > YAWN_THRESHOLD:
            new_state = "yawn"

    if new_state != current_state:
        current_state = new_state

        #choosing what image
        if new_state == "yawn" and yawn:
            display_img = random.choice(yawn)
        elif current_state == "closed" and closed:
            display_img = random.choice(closed)
        elif current_state == "neutral":
            display_img = None
    """
    200x200 image
    using h (height) and w (width)
    _ for ignoring the channel count

    same for the webcam's frame
    if the frame has enough room,
    paste the overlay into the top left corner
    """
    if display_img is not None:
        overlay = cv2.resize(display_img, (200, 200))
        h, w, _ = overlay.shape
        fh, fw, _ = frame.shape

        if fh >= 10 + h and fw >= 10 + w:
            frame[10 : 10 + h, 10 : 10 + w] = overlay

    #put status text
    cv2.putText(
        frame,
        f"State: {current_state} | Eyes:{eye_ratio:.2f} Yawn:{mouth_ratio:.2f}",
        (10, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )

    #opens/updates the camera
    cv2.imshow("Reaction Camera", frame)

    #exits when "q" is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"): #0xFF should make it work on Linux and macOS
        break

#closes webcam and opencv windows
landmarker.close()
cap.release()
cv2.destroyAllWindows()
