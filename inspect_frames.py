import cv2
import os

# Extract frames from the INPUT video (test3.mp4) to understand what it looks like
cap = cv2.VideoCapture("test3.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"test3.mp4 -> {w}x{h}, {fps:.1f} FPS, {total} frames")

os.makedirs("debug_frames", exist_ok=True)

# Save frames at 10%, 30%, 50%, 70%, 90% of video
for pct in [0.1, 0.3, 0.5, 0.7, 0.9]:
    frame_idx = int(total * pct)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if ret:
        path = f"debug_frames/input_frame_{int(pct*100):02d}pct.jpg"
        cv2.imwrite(path, frame)
        print(f"Saved {path}")
cap.release()

# Also extract from output video
cap2 = cv2.VideoCapture("output_lane_detection.mp4")
total2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
w2 = int(cap2.get(cv2.CAP_PROP_FRAME_WIDTH))
h2 = int(cap2.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"\noutput_lane_detection.mp4 -> {w2}x{h2}, {total2} frames")

for pct in [0.1, 0.3, 0.5, 0.7, 0.9]:
    frame_idx = int(total2 * pct)
    cap2.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap2.read()
    if ret:
        path = f"debug_frames/output_frame_{int(pct*100):02d}pct.jpg"
        cv2.imwrite(path, frame)
        print(f"Saved {path}")
cap2.release()
print("\nDone. Check debug_frames/ folder.")
