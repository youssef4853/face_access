import cv2
import os
import sys
import time

if len(sys.argv) < 2:
    print("Usage: python src/capture.py <your_name> [num_images]")
    sys.exit(1)

name = sys.argv[1]
num_images = int(sys.argv[2]) if len(sys.argv) > 2 else 15

save_dir = os.path.join("dataset", "enroll", name)
os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
count, last_save, started = 0, 0, False
print("Press SPACE to start auto-capture, Q to quit.")

while count < num_images:
    ok, frame = cap.read()
    if not ok:
        print("Cannot read from webcam.")
        break

    show = frame.copy()
    msg = f"{name}: {count}/{num_images}" if started else "Press SPACE to start"
    cv2.putText(show, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.imshow("Capture", show)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" "):
        started = True

    if started and time.time() - last_save > 0.6:
        cv2.imwrite(os.path.join(save_dir, f"{name}_{count:03d}.jpg"), frame)
        count += 1
        last_save = time.time()

cap.release()
cv2.destroyAllWindows()
print(f"Saved {count} images in {save_dir}")
