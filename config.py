"""
AirMouse Configuration
----------------------
All sensitivity, camera, smoothing, gesture, and UI settings live here.
Adjust these values to tune how AirMouse feels on your setup.
"""

# --- Camera Settings ---
CAMERA_INDEX = 0          # 0 is usually the built-in laptop webcam
FRAME_WIDTH = 1280        # Requested camera width in pixels
FRAME_HEIGHT = 720        # Requested camera height in pixels
MIRROR_FRAME = True       # Flip horizontally so movement feels natural

# --- Active Tracking Box (Normalized 0.0 to 1.0) ---
# Maps this inner region of the camera frame to your full screen,
# making it easy to reach screen corners without over-stretching your arm.
BOX_MARGIN_LEFT = 0.15
BOX_MARGIN_RIGHT = 0.15
BOX_MARGIN_TOP = 0.15
BOX_MARGIN_BOTTOM = 0.25

# --- Screen Safety Margin ---
# Keep the cursor a few pixels inside the screen edges so normal hand
# movement never triggers PyAutoGUI's corner FAILSAFE.
# Moving your physical mouse into a corner will still stop the app.
SCREEN_EDGE_MARGIN = 5

# --- Cursor Smoothing (One Euro Filter) ---
# Adaptive filter: smooths strongly when slow, responds quickly with low lag when fast.
ONE_EURO_MIN_CUTOFF = 1.0   # Minimum cutoff frequency in Hz (lower = smoother when slow)
ONE_EURO_BETA = 0.007       # Speed coefficient (higher = less lag when moving fast)
ONE_EURO_D_CUTOFF = 1.0     # Cutoff frequency for derivative (velocity) smoothing
CURSOR_DEADZONE_PX = 2      # Ignore tiny movements smaller than this many pixels

# --- Low-Light Handling ---
LOW_LIGHT_THRESHOLD = 65.0  # Grayscale mean (0-255) below which LOW LIGHT warning appears
LOW_LIGHT_ENHANCE = True    # Apply CLAHE to L-channel before MediaPipe in low light
CLAHE_CLIP_LIMIT = 2.5      # CLAHE contrast limit
CLAHE_TILE_SIZE = 8         # CLAHE tile grid size (N x N)

# --- MediaPipe HandLandmarker (Tasks API) ---
MODEL_PATH = "models/hand_landmarker.task"
MAX_NUM_HANDS = 1
HAND_PREFERENCE = "Right"   # "Right", "Left", or "Any"
MIN_HAND_DETECTION_CONFIDENCE = 0.6
MIN_HAND_PRESENCE_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.6

# --- Pinch & Click Settings (Normalized by hand size) ---
# Hysteresis uses separate engage/release thresholds to prevent jittery clicks.
PINCH_START_RATIO = 0.40        # Thumb + Index pinch engage threshold
PINCH_RELEASE_RATIO = 0.52      # Thumb + Index pinch release threshold
RIGHT_PINCH_START_RATIO = 0.35  # Thumb + Middle pinch engage threshold
RIGHT_PINCH_RELEASE_RATIO = 0.45

DOUBLE_CLICK_WINDOW = 0.50      # Seconds allowed between two quick pinches (Option A)
DRAG_HOLD_TIME = 0.30           # Hold left pinch this long to start dragging
PINCH_FREEZE_TIME = 0.12        # Briefly steady cursor when a pinch starts
LEFT_CLICK_COOLDOWN = 0.15      # Minimum seconds between left clicks to prevent bounce
LEFT_CLICK_FLASH_TIME = 0.50    # Seconds to display "LEFT CLICK" after a click
RIGHT_CLICK_COOLDOWN = 0.50     # Minimum seconds between right clicks

# --- Fist-to-Drag Settings (Normalized by hand size) ---
FIST_HOLD_TIME = 0.15           # Hold fist steadily this long before grabbing
FIST_FREEZE_TIME = 0.15         # Briefly steady cursor as the fist closes
FIST_CURL_RATIO = 0.65          # Max tip-to-MCP / hand_scale ratio to count as curled
FIST_RELEASE_RATIO = 0.80       # Min tip-to-MCP / hand_scale ratio to release fist

# --- Scroll Settings (Continuous Joystick-Style) ---
SCROLL_SPEED = 1500             # Full-speed scroll rate in wheel units/sec (~1 page/sec)
SCROLL_NEUTRAL_ZONE = 0.03      # Normalized vertical deadzone around start position
SCROLL_FULL_SPEED_OFFSET = 0.16 # Normalized distance from neutral to reach full speed
SCROLL_CLICK_LOCKOUT = 0.40     # Seconds after scroll ends during which clicks/pinch-drag are blocked

# --- Gesture Toggles ---
ENABLE_LEFT_CLICK = True
ENABLE_RIGHT_CLICK = True
ENABLE_DOUBLE_CLICK = True
ENABLE_PINCH_DRAG = True
ENABLE_FIST_DRAG = True
ENABLE_SCROLL = True
ENABLE_PALM_PAUSE = True

# --- Pause / Resume Settings ---
PAUSE_HOLD_TIME = 1.0           # Hold open palm for 1 second to toggle pause
PAUSE_COOLDOWN = 1.0            # Cooldown after toggling to avoid double-triggers

# --- UI & Window Settings ---
WINDOW_NAME = "AirMouse"
SHOW_PREVIEW = True
SHOW_LATENCY = True
PREVIEW_WIDTH = 480       # Initial preview window width in pixels (resizable)
LANDMARK_COLOR = (0, 255, 180)
CONNECTION_COLOR = (255, 255, 255)
BOX_COLOR_ACTIVE = (0, 220, 120)
BOX_COLOR_PAUSED = (0, 165, 255)
