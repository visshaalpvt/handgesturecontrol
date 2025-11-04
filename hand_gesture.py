import cv2
import mediapipe as mp
import numpy as np
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume


def _activate_audio_device(dev):
    """Try several attribute names to find and call the underlying COM Activate method.

    Different pycaw versions/wrappers may expose the IMMDevice in different attributes
    or expose Activate with different casing. Try common variants and return the
    result of Activate(...).
    """
    # Try direct call variants on the device object
    candidates = [
        # common direct method names
        "Activate",
        "activate",
        # attributes that may hold the underlying COM object
        "_dev",
        "_device",
        "device",
        "_pDevice",
        "_com_obj",
        "_impl",
    ]

    for name in candidates:
        if not hasattr(dev, name):
            continue

        attr = getattr(dev, name)

        # If attr is callable, assume it's the Activate method
        if callable(attr):
            try:
                return attr(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            except Exception:
                # if this fails, try next candidate
                continue

        # If attr is an object, try calling its Activate / activate
        try:
            if hasattr(attr, "Activate"):
                return attr.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            if hasattr(attr, "activate"):
                return attr.activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        except Exception:
            continue

    # As a last resort, try calling Activate on the original object if present
    if hasattr(dev, "Activate") and callable(getattr(dev, "Activate")):
        return dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)

    # If we get here, we couldn't find a usable Activate implementation
    raise AttributeError(
        "Audio device object does not expose an Activate method; check your pycaw/COM bindings"
    )

# Initialize mediapipe hands
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1)
mpDraw = mp.solutions.drawing_utils

# Initialize webcam
cap = cv2.VideoCapture(0)

# Initialize Pycaw for volume control
devices = AudioUtilities.GetSpeakers()
interface = _activate_audio_device(devices)
volume = cast(interface, POINTER(IAudioEndpointVolume))
volRange = volume.GetVolumeRange()
minVol, maxVol = volRange[0], volRange[1]

vol = 0
volBar = 400
volPer = 0

while True:
    success, img = cap.read()
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

            lmList = []
            for id, lm in enumerate(handLms.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy])

            if lmList:
                # Get coordinates for thumb and index finger
                x1, y1 = lmList[4][1], lmList[4][2]    # Thumb tip
                x2, y2 = lmList[8][1], lmList[8][2]    # Index tip

                # Draw line and circles
                cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
                cv2.circle(img, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
                cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

                length = np.hypot(x2 - x1, y2 - y1)

                # Hand range 20 - 200
                # Volume range -65 - 0
                vol = np.interp(length, [20, 200], [minVol, maxVol])
                volBar = np.interp(length, [20, 200], [400, 150])
                volPer = np.interp(length, [20, 200], [0, 100])

                volume.SetMasterVolumeLevel(vol, None)

                # Draw Volume bar
                cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 3)
                cv2.rectangle(img, (50, int(volBar)), (85, 400), (0, 255, 0), cv2.FILLED)
                cv2.putText(img, f'{int(volPer)} %', (40, 450), cv2.FONT_HERSHEY_COMPLEX,
                            1, (0, 255, 0), 3)

    cv2.imshow("Hand Gesture Volume Control", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
