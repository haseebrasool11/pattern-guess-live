# pattern guess live - apna mobile, apna pattern, seekhne ke liye
# camera mobile ki back dekhta hai, anguthay (thumb) ki harkat se
# system guess karta hai ke pattern kya tha.
# guess aik aik karke aata hai: pehla, ghalat ho to N dabao, phir doosra.
#
# keys:
#   C = calibration (keyboard se grid ko phone ke dots par set karo)
#   SPACE = recording start / stop (stop par pehla guess)
#   N = agla guess (doosra, teesra...)
#   T = thumb / index finger badlo (default THUMB hai, kyunke
#       main pattern anguthay se kholta hoon)
#   R = reset
#   0/1/2 = camera number badlo (calibration ke bahir)
#   Q = band karo
#
# calibration ke andar keys:
#   arrows ya W A S D = poora grid hilao (bara W A S D = tez)
#   [ ] = grid ki width kam / zyada
#   ; ' = grid ki height kam / zyada
#   + - = poora grid bara / chhota
#   1-9 = aik point select karo, phir arrows se sirf woh point hilao
#   0 = wapas poora grid select karo
#   mouse se point pakar kar drag bhi kar sakte ho
#   Enter = confirm, Esc = cancel (purana grid wapas)

import os
import sys
import time
import urllib.request

try:
    import cv2
except ImportError:
    print("opencv nahi mila. pehle ye chalao:")
    print("py -m pip install opencv-python numpy mediapipe")
    sys.exit(1)

try:
    import mediapipe as mp
except ImportError:
    print("mediapipe nahi mila. pehle ye chalao:")
    print("py -m pip install opencv-python numpy mediapipe")
    sys.exit(1)

from pattern_scorer import rank_patterns, NODES

# naye mediapipe mein purana mp.solutions wala tareeka khatam ho gaya hai
# is liye dono tareekay rakhe hain: purana mile to woh, warna naya Tasks wala
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")


def ensure_model():
    # model file zip ke sath aati hai, na ho to pehli dafa download hogi
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1000000:
        return MODEL_PATH
    print("hand model file nahi mili, download kar raha hoon (lagbhag 8 MB)...")
    print(MODEL_URL)
    try:
        tmp_path = MODEL_PATH + ".download"
        urllib.request.urlretrieve(MODEL_URL, tmp_path)
        os.replace(tmp_path, MODEL_PATH)
    except Exception as e:
        print("model download nahi hua:", e)
        print("internet on karke dobara chalao, ya upar wale link se")
        print("hand_landmarker.task download karke main.py ke sath rakho.")
        sys.exit(1)
    print("model download ho gaya.")
    return MODEL_PATH


# mediapipe hand landmarks: 4 = anguthay (thumb) ka sira,
# 8 = samne wali ungli (index finger) ka sira
THUMB_TIP = 4
INDEX_TIP = 8


class FingerTracker:
    # thumb ka sira (landmark 4) dhoondta hai, dono mediapipe versions par
    # T dabane se index finger (landmark 8) par switch ho jata hai

    def __init__(self):
        self.landmark = THUMB_TIP   # default thumb, main anguthay se kholta hoon
        self.mode = None
        self.hands = None
        self.landmarker = None
        self.last_ts = 0
        # pehle purana tareeka try karo (purane mediapipe par ye chalta hai)
        try:
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=1,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
            self.mode = "legacy"
            return
        except Exception:
            self.hands = None
        # naya tareeka: Tasks API HandLandmarker
        try:
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision
            options = vision.HandLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(
                    model_asset_path=ensure_model()),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5)
            self.landmarker = vision.HandLandmarker.create_from_options(options)
            self.mode = "tasks"
        except Exception as e:
            print("mediapipe haath wala hissa shuru nahi hua:", e)
            print("ye chalao: py -m pip install --upgrade mediapipe")
            sys.exit(1)

    @property
    def finger_name(self):
        return "THUMB" if self.landmark == THUMB_TIP else "INDEX"

    def toggle_finger(self):
        # T key: thumb <-> index finger
        self.landmark = INDEX_TIP if self.landmark == THUMB_TIP else THUMB_TIP
        return self.finger_name

    def fingertip(self, rgb, w, h):
        # (x, y) pixel wapas karo, haath na mile to None
        # jo finger select hai (default thumb = landmark 4) usi ka sira
        if self.mode == "legacy":
            result = self.hands.process(rgb)
            if result.multi_hand_landmarks:
                lm = result.multi_hand_landmarks[0].landmark[self.landmark]
                return (int(lm.x * w), int(lm.y * h))
            return None
        # Tasks API ko har frame ka time chahiye, aur time aage barhna chahiye
        ts = int(time.monotonic() * 1000)
        if ts <= self.last_ts:
            ts = self.last_ts + 1
        self.last_ts = ts
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, ts)
        if result.hand_landmarks:
            lm = result.hand_landmarks[0][self.landmark]
            return (int(lm.x * w), int(lm.y * h))
        return None

    def close(self):
        if self.hands is not None:
            self.hands.close()
        if self.landmarker is not None:
            self.landmarker.close()


# grid ke 9 points screen par kahan hain (calibration se badalte hain)
# tartib screen ke hisaab se hai: upar-left, upar-beech, upar-right,
# phir beech wali row, phir neeche wali row
grid_pts = None       # list of 9 (x, y) pixel points
trajectory = []       # ungli ke points recording ke doran
recording = False
guesses = []          # ranked guesses
guess_index = 0
calibrating = False
calib_backup = None   # calibration se pehle wala grid, Esc par wapas
calib_selected = 0    # 0 = poora grid, 1-9 = sirf woh aik point
calib_dragging = False


def default_grid(w, h):
    # shuru mein beech mein aik grid bana do, C se theek kar lena
    cx, cy = w // 2, h // 2
    s = min(w, h) // 5
    return [(cx + (x - 1) * s, cy + (y - 1) * s)
            for y in range(3) for x in range(3)]


# --- calibration ki chhoti calculations ---
# ye alag rakhi hain taake bina camera ke bhi test ho jayein.
# har function nayi list wapas karta hai, purani list nahi badalta.

def grid_center(grid):
    return (sum(p[0] for p in grid) / len(grid),
            sum(p[1] for p in grid) / len(grid))


def move_grid(grid, dx, dy):
    # poora grid dx, dy pixel hilao
    return [(x + dx, y + dy) for x, y in grid]


def move_point(grid, index, dx, dy):
    # sirf aik point hilao, baaki waisay ke waisay
    out = list(grid)
    x, y = out[index]
    out[index] = (x + dx, y + dy)
    return out


def scale_grid(grid, factor):
    # poora grid beech wale point se bara/chhota karo
    cx, cy = grid_center(grid)
    return [(cx + (x - cx) * factor, cy + (y - cy) * factor)
            for x, y in grid]


def resize_grid(grid, width_factor, height_factor):
    # sirf width ya sirf height badlo, beech wala point wahi rehta hai
    cx, cy = grid_center(grid)
    return [(cx + (x - cx) * width_factor, cy + (y - cy) * height_factor)
            for x, y in grid]


def pixel_to_grid(px, py):
    # pixel point ko grid coordinates mein badlo
    # grid ke 4 konon se bilinear hisaab, terha phone bhi chal jata hai
    # konay: 0=top-left, 2=top-right, 6=bottom-left, 8=bottom-right
    tl, tr, bl, br = grid_pts[0], grid_pts[2], grid_pts[6], grid_pts[8]
    # pehle u (left-right) aur v (upar-neeche) andaza lagao
    # chhota sa iterative hisaab, 20 dafa kaafi hai
    u, v = 0.5, 0.5
    for _ in range(20):
        x = (1 - u) * (1 - v) * tl[0] + u * (1 - v) * tr[0] \
            + (1 - u) * v * bl[0] + u * v * br[0]
        y = (1 - u) * (1 - v) * tl[1] + u * (1 - v) * tr[1] \
            + (1 - u) * v * bl[1] + u * v * br[1]
        dx, dy = px - x, py - y
        if abs(dx) < 0.5 and abs(dy) < 0.5:
            break
        # gradient ka andaza
        ex = (1 - v) * (tr[0] - tl[0]) + v * (br[0] - bl[0])
        ey = (1 - v) * (tr[1] - tl[1]) + v * (br[1] - bl[1])
        fx = (1 - u) * (bl[0] - tl[0]) + u * (br[0] - tr[0])
        fy = (1 - u) * (bl[1] - tl[1]) + u * (br[1] - tr[1])
        det = ex * fy - ey * fx
        if abs(det) < 1e-6:
            break
        u += (dx * fy - dy * fx) / det
        v += (ex * dy - ey * dx) / det
    return (u * 2, v * 2)   # 0..2 grid coordinates


def grid_to_pixel(gx, gy):
    tl, tr, bl, br = grid_pts[0], grid_pts[2], grid_pts[6], grid_pts[8]
    u, v = gx / 2, gy / 2
    x = (1 - u) * (1 - v) * tl[0] + u * (1 - v) * tr[0] \
        + (1 - u) * v * bl[0] + u * v * br[0]
    y = (1 - u) * (1 - v) * tl[1] + u * (1 - v) * tr[1] \
        + (1 - u) * v * bl[1] + u * v * br[1]
    return (int(x), int(y))


def on_mouse(event, x, y, flags, param):
    # calibration mein mouse bhi chal sakta hai: point pakro aur drag karo
    global grid_pts, calib_selected, calib_dragging
    if not calibrating or grid_pts is None:
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        # sab se qareeb wala point select karo, agar qareeb ho to
        best, best_dist = None, 60
        for i, (gx, gy) in enumerate(grid_pts):
            d = ((gx - x) ** 2 + (gy - y) ** 2) ** 0.5
            if d < best_dist:
                best, best_dist = i, d
        if best is not None:
            calib_selected = best + 1
            calib_dragging = True
            grid_pts = move_point(grid_pts, best,
                                  x - grid_pts[best][0],
                                  y - grid_pts[best][1])
    elif event == cv2.EVENT_MOUSEMOVE and calib_dragging \
            and 1 <= calib_selected <= 9:
        i = calib_selected - 1
        grid_pts = move_point(grid_pts, i,
                              x - grid_pts[i][0], y - grid_pts[i][1])
    elif event == cv2.EVENT_LBUTTONUP:
        calib_dragging = False


def make_guess():
    global guesses, guess_index
    if len(trajectory) < 10:
        print("trajectory bohat chhoti hai, dobara try karo")
        return
    grid_traj = [pixel_to_grid(x, y) for x, y in trajectory]
    guesses = rank_patterns(grid_traj, top_k=5)
    guess_index = 0
    show_guess()


def phone_number(p):
    # camera phone ki back dekhta hai, is liye screen ka left phone ka right hai
    # guess ka number phone ke asal dot ke hisaab se batao (1<->3, 4<->6, 7<->9)
    row, col = divmod(p, 3)
    return row * 3 + (2 - col) + 1


def show_guess():
    if not guesses:
        return
    pat, score = guesses[guess_index]
    print()
    print("guess", guess_index + 1, ":",
          "-".join(str(phone_number(p)) for p in pat),
          " (score", score, ")")
    print("sahi hai? ghalat hai to N dabao, agla guess aayega")


# arrow keys ke code har system par alag hote hain, dono rakh liye hain
ARROW_KEYS = {
    2490368: (0, -1), 65362: (0, -1),    # up
    2621440: (0, 1), 65364: (0, 1),      # down
    2424832: (-1, 0), 65361: (-1, 0),    # left
    2555904: (1, 0), 65363: (1, 0),      # right
}


def calibration_key(code):
    # calibration ke andar aik key ka kaam. True wapas matlab
    # calibration khatam ho gayi (Enter ya Esc).
    global grid_pts, calibrating, calib_backup, calib_selected

    if code in ARROW_KEYS:
        dx, dy = ARROW_KEYS[code]
        step = 4
        if calib_selected == 0:
            grid_pts = move_grid(grid_pts, dx * step, dy * step)
        else:
            grid_pts = move_point(grid_pts, calib_selected - 1,
                                  dx * step, dy * step)
        return False

    key = code & 0xFF
    # W A S D bhi arrows jaisay hain, bara letter matlab tez harkat
    wasd = {ord('w'): (0, -1), ord('s'): (0, 1),
            ord('a'): (-1, 0), ord('d'): (1, 0)}
    lower = key + 32 if 65 <= key <= 90 else key
    if lower in wasd:
        dx, dy = wasd[lower]
        step = 16 if 65 <= key <= 90 else 4
        if calib_selected == 0:
            grid_pts = move_grid(grid_pts, dx * step, dy * step)
        else:
            grid_pts = move_point(grid_pts, calib_selected - 1,
                                  dx * step, dy * step)
    elif key == ord('['):
        grid_pts = resize_grid(grid_pts, 0.98, 1.0)
    elif key == ord(']'):
        grid_pts = resize_grid(grid_pts, 1.02, 1.0)
    elif key == ord(';'):
        grid_pts = resize_grid(grid_pts, 1.0, 0.98)
    elif key == ord("'"):
        grid_pts = resize_grid(grid_pts, 1.0, 1.02)
    elif key in (ord('+'), ord('=')):
        grid_pts = scale_grid(grid_pts, 1.03)
    elif key in (ord('-'), ord('_')):
        grid_pts = scale_grid(grid_pts, 0.97)
    elif ord('0') <= key <= ord('9'):
        # 0 = poora grid, 1-9 = sirf woh point
        calib_selected = key - ord('0')
        if calib_selected == 0:
            print("calibration: poora grid select hai")
        else:
            print("calibration: point", calib_selected,
                  "select hai, arrows se hilao")
    elif key in (13, 10):   # Enter
        calibrating = False
        calib_backup = None
        calib_selected = 0
        print("calibration confirm ho gayi. ab SPACE daba kar pattern banao")
        return True
    elif key == 27:   # Esc
        if calib_backup is not None:
            grid_pts = calib_backup
        calibrating = False
        calib_backup = None
        calib_selected = 0
        print("calibration cancel, purana grid wapas aa gaya")
        return True
    return False


def main():
    global grid_pts, trajectory, recording, guesses, guess_index
    global calibrating, calib_backup, calib_selected

    cam_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cap = cv2.VideoCapture(cam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print("camera", cam_index, "nahi khula.")
        print("DroidCam/Iriun on hai? doosra number try karo: py main.py 1")
        return

    tracker = FingerTracker()

    cv2.namedWindow("Pattern Guess Live")
    cv2.setMouseCallback("Pattern Guess Live", on_mouse)

    print("camera on hai. pehle C daba kar calibration karo")
    print("tracking: THUMB (angutha) - badalna hai to T dabao")
    print("keys: C calibrate | SPACE record | N agla guess | "
          "T thumb/index | R reset | Q band")

    finger = None
    while True:
        ok, frame = cap.read()
        if not ok:
            print("camera se frame nahi aa raha")
            break
        frame = cv2.flip(frame, 1)   # sheeshe jaisa, asaan lagta hai
        h, w = frame.shape[:2]
        if grid_pts is None:
            grid_pts = default_grid(w, h)

        # select ki hui finger dhundo (default thumb ka sira, landmark 4)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finger = tracker.fingertip(rgb, w, h)
        if finger:
            cv2.circle(frame, finger, 10, (0, 255, 255), -1)
            cv2.putText(frame, tracker.finger_name,
                        (finger[0] + 14, finger[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if recording and finger:
            trajectory.append(finger)

        # grid ke dots banao. number phone ke asal dot ke hisaab se hai,
        # is liye screen par upar wali row 3 2 1 nazar aayegi
        for i, (gx, gy) in enumerate(grid_pts):
            gx, gy = int(gx), int(gy)
            selected = calibrating and calib_selected == i + 1
            color = (0, 255, 255) if selected else (255, 200, 0)
            cv2.circle(frame, (gx, gy), 18 if selected else 14, color, 3)
            cv2.putText(frame, str(phone_number(i)), (gx - 5, gy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        # grid ki lines, taake shape samajh aaye
        for row in range(3):
            for col in range(2):
                a = grid_pts[row * 3 + col]
                b = grid_pts[row * 3 + col + 1]
                cv2.line(frame, (int(a[0]), int(a[1])),
                         (int(b[0]), int(b[1])), (120, 120, 120), 1)
        for col in range(3):
            for row in range(2):
                a = grid_pts[row * 3 + col]
                b = grid_pts[(row + 1) * 3 + col]
                cv2.line(frame, (int(a[0]), int(a[1])),
                         (int(b[0]), int(b[1])), (120, 120, 120), 1)

        # ungli ka rasta banao
        for a, b in zip(trajectory, trajectory[1:]):
            cv2.line(frame, a, b, (0, 255, 0), 3)

        # guess wala pattern banao (aik waqt mein sirf aik guess)
        if guesses and not recording and not calibrating:
            pat, score = guesses[guess_index]
            pts = [grid_to_pixel(*NODES[p]) for p in pat]
            for a, b in zip(pts, pts[1:]):
                cv2.line(frame, a, b, (0, 0, 255), 4)
            for i, pt in enumerate(pts):
                cv2.circle(frame, pt, 18, (0, 0, 255), -1)
                cv2.putText(frame, str(i + 1), (pt[0] - 6, pt[1] + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            label = "Guess %d: %s" % (
                guess_index + 1,
                "-".join(str(phone_number(p)) for p in pat))
            cv2.putText(frame, label, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            cv2.putText(frame, "ghalat hai to N dabao", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if calibrating:
            if calib_selected == 0:
                msg = "CALIBRATION: poora grid (arrows/WASD hilao)"
            else:
                msg = "CALIBRATION: point %d select (arrows hilao, 0=poora)" \
                    % calib_selected
            cv2.putText(frame, msg, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, "[ ] width   ; ' height   + - size",
                        (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)
            cv2.putText(frame, "1-9 point select, Enter confirm, Esc cancel",
                        (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)
        elif recording:
            cv2.putText(frame, "RECORDING... pattern banao, phir SPACE",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        elif not guesses:
            cv2.putText(frame, "C = calibration, SPACE = record",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)

        # screen par hamesha dikhao konsi finger track ho rahi hai
        cv2.putText(frame,
                    "Tracking: %s  (T = thumb/index badlo)" % tracker.finger_name,
                    (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 2)

        cv2.imshow("Pattern Guess Live", frame)
        # waitKeyEx arrow keys ke poore code deta hai
        code = cv2.waitKeyEx(1)
        if code == -1:
            continue

        if calibrating:
            calibration_key(code)
            continue

        key = code & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('c'):
            calibrating = True
            calib_backup = list(grid_pts)
            calib_selected = 0
            print("calibration shuru. grid ko phone ke 9 dots par set karo")
            print("arrows/WASD = poora grid, [ ] width, ; ' height, + - size")
            print("1-9 = aik point, 0 = poora grid, Enter confirm, Esc cancel")
            print("screen par number phone ke hisaab se hain: upar row 3 2 1,")
            print("kyunke camera phone ki back dekhta hai, left-right ulta hai")
        elif key == ord(' '):
            if not recording:
                trajectory = []
                guesses = []
                recording = True
                print("recording shuru... apna pattern banao")
            else:
                recording = False
                print("recording band. guess nikaal raha hoon...")
                make_guess()
        elif key == ord('n'):
            if guesses and guess_index < len(guesses) - 1:
                guess_index += 1
                show_guess()
            elif guesses:
                print("aur guess nahi hai, R daba kar dobara try karo")
        elif key == ord('t'):
            print("ab tracking:", tracker.toggle_finger())
        elif key == ord('r'):
            trajectory = []
            guesses = []
            guess_index = 0
            recording = False
            print("reset ho gaya")
        elif key in (ord('0'), ord('1'), ord('2')):
            new_index = key - ord('0')
            cap.release()
            cap = cv2.VideoCapture(new_index)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            grid_pts = None
            print("camera", new_index, "par switch ho gaya")

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
