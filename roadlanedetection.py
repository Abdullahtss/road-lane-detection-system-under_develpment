import cv2
import numpy as np
import time

# ─────────────────────────────────────────────
# Task B1: Edge Detection using OpenCV Canny
# ─────────────────────────────────────────────
def canny(image):
    """Convert to grayscale, apply Gaussian blur, then Canny edge detection."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    canny_img = cv2.Canny(blur, 50, 150)
    return canny_img


# ─────────────────────────────────────────────
# Task B1: Region of Interest (ROI)
# ─────────────────────────────────────────────
def ROI(image):
    """Mask the image to only keep the road region (triangular ROI)."""
    height = image.shape[0]
    width  = image.shape[1]
    triangle = np.array([[
        (int(width * 0.1), height),
        (int(width * 0.9), height),
        (int(width * 0.5), int(height * 0.4))
    ]])
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, triangle, 255)
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image


# ─────────────────────────────────────────────
# Helper: compute (x1,y1,x2,y2) from slope/intercept
# ─────────────────────────────────────────────
def coordinates(image, line_parameters):
    """Convert slope-intercept form to pixel coordinates spanning the ROI."""
    slope     = float(line_parameters[0])
    intercept = float(line_parameters[1])
    if slope == 0 or slope != slope or abs(slope) == float('inf'):
        return None
    h  = int(image.shape[0])
    w  = int(image.shape[1])
    y1 = h
    y2 = int(h * (3 / 5))
    x1_f = (y1 - intercept) / slope
    x2_f = (y2 - intercept) / slope
    if x1_f != x1_f or x2_f != x2_f:
        return None
    if abs(x1_f) == float('inf') or abs(x2_f) == float('inf'):
        return None
    x1 = int(max(-w, min(int(x1_f), 2 * w)))
    x2 = int(max(-w, min(int(x2_f), 2 * w)))
    return [x1, y1, x2, y2]


# ─────────────────────────────────────────────
# Task B1: Separate left/right lanes & average
# ─────────────────────────────────────────────
def average_slope(image, lines):
    """
    Separate Hough lines into left (negative slope) and right (positive slope),
    average each group, and return the two representative lane lines.
    Returns: (left_line, right_line) — each may be None if not detected.
    """
    left_fit  = []
    right_fit = []

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        if x2 == x1:
            continue
        params    = np.polyfit((x1, x2), (y1, y2), 1)
        slope     = params[0]
        intercept = params[1]
        if slope < 0:
            left_fit.append((slope, intercept))
        else:
            right_fit.append((slope, intercept))

    left_line  = None
    right_line = None

    if len(left_fit) > 0:
        left_fit_avg = np.average(left_fit, axis=0)
        left_line    = coordinates(image, left_fit_avg)

    if len(right_fit) > 0:
        right_fit_avg = np.average(right_fit, axis=0)
        right_line    = coordinates(image, right_fit_avg)

    return left_line, right_line


# ─────────────────────────────────────────────
# Draw detected lane lines on a blank canvas
# ─────────────────────────────────────────────
def display_line(image, left_line, right_line):
    """Draw left (green) and right (blue) lane lines on a blank image."""
    line_image = np.zeros_like(image)
    if left_line is not None:
        try:
            x1, y1, x2, y2 = [int(v) for v in left_line]
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 10)
        except Exception:
            pass
    if right_line is not None:
        try:
            x1, y1, x2, y2 = [int(v) for v in right_line]
            cv2.line(line_image, (x1, y1), (x2, y2), (255, 0, 0), 10)
        except Exception:
            pass
    return line_image


# ─────────────────────────────────────────────
# Task B3: Lane Violation Detection
# ─────────────────────────────────────────────
def detect_violation(image, left_line, right_line, tolerance=80):
    """
    Vehicle center = image center X (camera mounted at vehicle center).
    Lane center    = midpoint of bottom x-coords of left & right lines.
    Violation when |vehicle_center - lane_center| > tolerance.
    """
    frame_width    = image.shape[1]
    vehicle_center = frame_width // 2

    left_x  = int(left_line[0])  if left_line  is not None else None
    right_x = int(right_line[0]) if right_line is not None else None

    if left_x is not None and right_x is not None:
        lane_center = (left_x + right_x) // 2
        offset      = vehicle_center - lane_center
        violation   = abs(offset) > tolerance
    else:
        lane_center = None
        offset      = None
        violation   = False

    return violation, vehicle_center, lane_center, offset


# ─────────────────────────────────────────────
# Draw HUD overlay on the frame
# ─────────────────────────────────────────────
def draw_hud(frame, fps, frame_count, violation, vehicle_center, lane_center, offset,
             total_violations, total_frames_with_both_lanes):
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 110), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness  = 2

    cv2.putText(frame, f"FPS: {fps:.1f}   Frame: {frame_count}",
                (10, 28), font, font_scale, (255, 255, 255), thickness)

    if lane_center is not None:
        cv2.putText(frame,
                    f"Vehicle Center: {vehicle_center}px  |  Lane Center: {lane_center}px  |  Offset: {offset:+d}px",
                    (10, 58), font, font_scale, (200, 200, 200), thickness)
    else:
        cv2.putText(frame, "Lane center: N/A (lane lines not fully detected)",
                    (10, 58), font, font_scale, (200, 200, 200), thickness)

    if violation:
        status_text  = "!! LANE VIOLATION !!"
        status_color = (0, 0, 255)
    else:
        status_text  = "Lane OK"
        status_color = (0, 220, 0)

    cv2.putText(frame, status_text, (10, 90), font, font_scale, status_color, thickness + 1)

    if total_frames_with_both_lanes > 0:
        accuracy  = 100.0 * (1 - total_violations / total_frames_with_both_lanes)
        stats_txt = f"Violations: {total_violations} / {total_frames_with_both_lanes}  Acc: {accuracy:.1f}%"
    else:
        stats_txt = "Violations: 0"

    text_size, _ = cv2.getTextSize(stats_txt, font, font_scale, thickness)
    cv2.putText(frame, stats_txt,
                (w - text_size[0] - 10, 28), font, font_scale, (255, 220, 100), thickness)

    cv2.line(frame, (vehicle_center, h - 60), (vehicle_center, h), (255, 255, 255), 2)
    if lane_center is not None:
        cv2.line(frame, (lane_center, h - 60), (lane_center, h), (0, 255, 255), 2)

    return frame


# ═══════════════════════════════════════════════════════════════
#  MAIN — Video processing loop
# ═══════════════════════════════════════════════════════════════
VIOLATION_TOLERANCE = 80   # pixels — tune as needed

cap = cv2.VideoCapture("test4.mp4")

# ── Output video writer ──────────────────────────────────────
fps_in  = cap.get(cv2.CAP_PROP_FPS) or 30
width   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc  = cv2.VideoWriter_fourcc(*'mp4v')
out     = cv2.VideoWriter("output_lane_detection.mp4", fourcc, fps_in, (width, height))

# ── Stats counters ───────────────────────────────────────────
frame_count                  = 0
total_violations             = 0
total_frames_with_both_lanes = 0
fps                          = 0.0
start_time                   = time.time()
fps_timer                    = time.time()
fps_frame_count              = 0

print("Processing video... Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count     += 1
    fps_frame_count += 1

    # ── Task B1: Edge detection + ROI ───────────────────────
    canny_image   = canny(frame)
    cropped_image = ROI(canny_image)

    # ── Task B1: Hough Transform for lane lines ──────────────
    lines = cv2.HoughLinesP(cropped_image, 2, np.pi / 180, 100,
                            np.array([]), minLineLength=40, maxLineGap=5)

    # ── Separate left/right lanes ────────────────────────────
    if lines is not None:
        left_line, right_line = average_slope(frame, lines)
    else:
        left_line, right_line = None, None

    # ── Task B3: Lane Violation Detection ───────────────────
    violation, vehicle_center, lane_center, offset = detect_violation(
        frame, left_line, right_line, tolerance=VIOLATION_TOLERANCE
    )

    # Count stats only when both lanes are visible
    if left_line is not None and right_line is not None:
        total_frames_with_both_lanes += 1
        if violation:
            total_violations += 1

    # ── Compose output frame ─────────────────────────────────
    line_image  = display_line(frame, left_line, right_line)
    final_image = cv2.addWeighted(frame, 0.8, line_image, 1, 1)

    # ── Compute FPS (rolling, updated every 0.5 s) ───────────
    elapsed = time.time() - fps_timer
    if elapsed >= 0.5:
        fps             = fps_frame_count / elapsed
        fps_timer       = time.time()
        fps_frame_count = 0

    # ── Draw HUD overlay ─────────────────────────────────────
    final_image = draw_hud(
        final_image, fps, frame_count,
        violation, vehicle_center, lane_center, offset,
        total_violations, total_frames_with_both_lanes
    )

    # ── Write to output video ────────────────────────────────
    out.write(final_image)

    # ── Display ──────────────────────────────────────────────
    cv2.imshow("Road Lane Violation Detection", final_image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ── Release resources ────────────────────────────────────────
cap.release()
out.release()
cv2.destroyAllWindows()

# ═══════════════════════════════════════════════════════════════
#  Final Summary Stats (Task B Submission Requirement)
# ═══════════════════════════════════════════════════════════════
total_time = time.time() - start_time
avg_fps    = frame_count / total_time if total_time > 0 else 0
correct    = total_frames_with_both_lanes - total_violations
accuracy   = (correct / total_frames_with_both_lanes * 100) if total_frames_with_both_lanes > 0 else 0

print("\n" + "=" * 55)
print("         ROAD LANE DETECTION — FINAL STATS")
print("=" * 55)
print(f"  Total frames processed        : {frame_count}")
print(f"  Total processing time         : {total_time:.2f} s")
print(f"  Average FPS                   : {avg_fps:.2f}")
print(f"  Frames with both lanes visible: {total_frames_with_both_lanes}")
print(f"  Lane violations detected      : {total_violations}")
print(f"  Correct (no violation) frames : {correct}")
print(f"  Detector accuracy             : {accuracy:.2f}%")
print(f"  Output video saved to         : output_lane_detection.mp4")
print("=" * 55)