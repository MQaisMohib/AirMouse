"""
AirMouse Configuration
----------------------
All sensitivity, camera, smoothing, gesture, and UI settings live here.
Adjust these values to tune how AirMouse feels on your setup.
"""

# --- Camera Settings ---
CAMERA_INDEX = 0          # 0 is usually the built-in laptop webcam
CAMERA_WIDTH = 1280       # Requested camera width in pixels
CAMERA_HEIGHT = 720       # Requested camera height in pixels
CAMERA_FPS = 60           # Requested camera FPS
CAMERA_USE_MJPG = True    # Request MJPG codec for lower latency / higher FPS
FRAME_WIDTH = CAMERA_WIDTH
FRAME_HEIGHT = CAMERA_HEIGHT
MIRROR_FRAME = True       # Flip horizontally so movement feels natural

# --- Active Tracking Box (Normalized 0.0 to 1.0) ---
# Maps this inner region of the camera frame to your full screen.
# A larger box requires slightly more hand travel per screen pixel, giving finer control.
BOX_MARGIN_LEFT = 0.10
BOX_MARGIN_RIGHT = 0.10
BOX_MARGIN_TOP = 0.10
BOX_MARGIN_BOTTOM = 0.18

# --- Screen Safety Margin ---
# Keep the cursor a few pixels inside the screen edges so normal hand
# movement never triggers PyAutoGUI's corner FAILSAFE.
# Moving your physical mouse into a corner will still stop the app.
SCREEN_EDGE_MARGIN = 5

# --- Cursor Smoothing & Acceleration (Phase 7) ---
# Presets: "Precise", "Balanced", "Fast"
SMOOTHNESS_PRESET = "Balanced"

SMOOTHNESS_PRESETS = {
    "Precise": {
        "ONE_EURO_MIN_CUTOFF": 0.55,
        "ONE_EURO_BETA": 0.005,
        "LANDMARK_ONE_EURO_MIN_CUTOFF": 0.85,
        "LANDMARK_ONE_EURO_BETA": 0.012,
        "CURSOR_PREDICTION_MS": 6.0,
        "ACCEL_SLOW_GAIN": 0.50,
        "ACCEL_FAST_GAIN": 0.90,
        "ACCEL_SPEED_THRESHOLD": 0.70,
    },
    "Balanced": {
        "ONE_EURO_MIN_CUTOFF": 0.75,
        "ONE_EURO_BETA": 0.007,
        "LANDMARK_ONE_EURO_MIN_CUTOFF": 1.2,
        "LANDMARK_ONE_EURO_BETA": 0.02,
        "CURSOR_PREDICTION_MS": 10.0,
        "ACCEL_SLOW_GAIN": 0.60,
        "ACCEL_FAST_GAIN": 1.00,
        "ACCEL_SPEED_THRESHOLD": 0.60,
    },
    "Fast": {
        "ONE_EURO_MIN_CUTOFF": 1.2,
        "ONE_EURO_BETA": 0.015,
        "LANDMARK_ONE_EURO_MIN_CUTOFF": 1.8,
        "LANDMARK_ONE_EURO_BETA": 0.04,
        "CURSOR_PREDICTION_MS": 16.0,
        "ACCEL_SLOW_GAIN": 0.75,
        "ACCEL_FAST_GAIN": 1.35,
        "ACCEL_SPEED_THRESHOLD": 0.45,
    },
}

_ACTIVE_PRESET = SMOOTHNESS_PRESETS.get(SMOOTHNESS_PRESET, SMOOTHNESS_PRESETS["Balanced"])

# Screen-space One Euro Filter (cursor thread)
ONE_EURO_MIN_CUTOFF = _ACTIVE_PRESET["ONE_EURO_MIN_CUTOFF"]
ONE_EURO_BETA = _ACTIVE_PRESET["ONE_EURO_BETA"]
ONE_EURO_D_CUTOFF = 1.0

# Landmark-space One Euro Filter (index fingertip)
LANDMARK_ONE_EURO_MIN_CUTOFF = _ACTIVE_PRESET["LANDMARK_ONE_EURO_MIN_CUTOFF"]
LANDMARK_ONE_EURO_BETA = _ACTIVE_PRESET["LANDMARK_ONE_EURO_BETA"]
LANDMARK_ONE_EURO_D_CUTOFF = 1.0

# Gesture ratio One Euro Filter (pinch & fist ratios)
RATIO_ONE_EURO_MIN_CUTOFF = 6.0
RATIO_ONE_EURO_BETA = 0.50
RATIO_ONE_EURO_D_CUTOFF = 1.0
RATIO_MEDIAN_WINDOW = 3         # Median filter window for pinch/fist ratios

# High-frequency cursor glide thread & velocity prediction
CURSOR_UPDATE_HZ = 144          # Target cursor update frequency in Hz
CURSOR_PREDICTION_MS = _ACTIVE_PRESET["CURSOR_PREDICTION_MS"]
CURSOR_DEADZONE_PX = 2          # Ignore tiny movements smaller than this many pixels

# Pointer landmark & cursor control
POINTER_LANDMARK = "INDEX_BLEND"    # "INDEX_TIP" (8), "INDEX_DIP" (7), "INDEX_PIP" (6), "INDEX_BLEND" (avg 8 & 6)
CURSOR_SENSITIVITY = 1.0            # Multiplies movement from active-box center (< 1.0 = slower/finer)
MAX_CURSOR_SPEED_PX_PER_SEC = 2400.0  # Clamp sudden glitch jumps in screen pixels/sec

# Speed-based pointer acceleration (normalized box units/sec)
ACCEL_ENABLED = True
PRECISION_GAIN = _ACTIVE_PRESET["ACCEL_SLOW_GAIN"]
ACCEL_SLOW_GAIN = PRECISION_GAIN
ACCEL_FAST_GAIN = _ACTIVE_PRESET["ACCEL_FAST_GAIN"]
ACCEL_SPEED_THRESHOLD = _ACTIVE_PRESET["ACCEL_SPEED_THRESHOLD"]

# Pinch anchoring & dropout grace
PINCH_ANCHOR_MS = 120           # Snap click to cursor position this many ms before pinch
PINCH_HISTORY_MS = 300          # How long to keep cursor position history
HAND_DROPOUT_GRACE_MS = 120     # Tolerate brief missing-hand frames before releasing drag
DRAG_DEADZONE_PX = 15           # Pinch-drag requires moving > this px after hold (when enabled)

# --- Low-Light Handling ---
LOW_LIGHT_THRESHOLD = 65.0  # Grayscale mean (0-255) below which LOW LIGHT warning appears
LOW_LIGHT_ENHANCE = True    # Apply CLAHE to L-channel before MediaPipe in low light
CLAHE_CLIP_LIMIT = 2.5      # CLAHE contrast limit
CLAHE_TILE_SIZE = 8         # CLAHE tile grid size (N x N)

# --- Two-Hand Mode & Handedness ---
TWO_HAND_MODE = True            # Enable primary + secondary hand roles when 2 hands visible
PRIMARY_HAND = "Right"          # "Right" or "Left"
SWAP_HANDS = False              # Swap primary and secondary hand roles
SECONDARY_CAN_TAKE_CURSOR = False  # If True, secondary hand moves cursor when primary is lost
MODEL_PATH = "models/hand_landmarker.task"
MAX_NUM_HANDS = 1
HAND_PREFERENCE = "Right"       # Single-hand fallback preference: "Right", "Left", or "Any"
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
DRAG_HOLD_TIME = 0.60           # Hold left pinch this long (if ENABLE_PINCH_DRAG) before dragging
PINCH_DRAG_HOLD_TIME = DRAG_HOLD_TIME
PINCH_FREEZE_TIME = 0.14        # Briefly steady cursor when a pinch starts
LEFT_CLICK_COOLDOWN = 0.15      # Minimum seconds between left clicks to prevent bounce
LEFT_CLICK_FLASH_TIME = 0.50    # Seconds to display "LEFT CLICK" after a click
PINCH_HISTORY_FRAMES = 3        # Check last N frames so quick pinches are never missed
PINCH_DROPOUT_FRAMES = 2        # Tolerate up to N missing-hand frames during a pinch
DEBUG_CLICK = False             # Set True to print per-frame pinch/click diagnostic logs
RIGHT_CLICK_COOLDOWN = 0.50     # Minimum seconds between right clicks
MIDDLE_PINCH_START_RATIO = 0.35 # Thumb + Ring pinch engage threshold
MIDDLE_PINCH_RELEASE_RATIO = 0.45
MIDDLE_CLICK_COOLDOWN = 0.50    # Minimum seconds between middle clicks

# --- Fist-to-Drag Settings (Normalized by hand size) ---
FIST_HOLD_TIME = 0.15           # Hold fist steadily this long before grabbing
FIST_FREEZE_TIME = 0.15         # Briefly steady cursor as the fist closes
FIST_CURL_RATIO = 0.65          # Max tip-to-MCP / hand_scale ratio to count as curled
FIST_RELEASE_RATIO = 0.80       # Min tip-to-MCP / hand_scale ratio to release fist

# --- Scroll Settings (Continuous Joystick-Style) ---
SCROLL_SPEED = 1500             # Full-speed scroll rate in wheel units/sec (~1 page/sec)
SCROLL_NEUTRAL_ZONE = 0.03      # Normalized vertical deadzone around start position
SCROLL_FULL_SPEED_OFFSET = 0.16 # Normalized distance from neutral to reach full speed
SCROLL_FINE_ZONE = 0.06         # Fine-scroll zone near neutral for precise small steps
SCROLL_FINE_GAIN = 0.35         # Speed multiplier inside the fine-scroll zone
SCROLL_EASE_RATE = 10.0         # Smooth ramp-up / ramp-down rate (1/sec)
SCROLL_CLICK_LOCKOUT = 0.40     # Seconds after scroll ends during which clicks/pinch-drag are blocked

# --- Secondary Hand & Two-Hand Gesture Settings ---
VOLUME_NEUTRAL_ZONE = 0.03      # Vertical deadzone for secondary volume pinch
VOLUME_STEP_INTERVAL = 0.12     # Minimum seconds between volume key steps
ZOOM_DEADZONE = 0.015           # Minimum two-hand distance change to trigger zoom
ZOOM_SENSITIVITY = 2500         # Zoom wheel units per normalized distance delta
WINDOW_SWITCH_SWIPE_SPEED = 1.2 # Min horizontal swipe speed (normalized x/sec) for Alt+Tab
WINDOW_SWITCH_COOLDOWN = 0.80   # Cooldown in seconds between window switches

# --- Gesture Toggles ---
ENABLE_LEFT_CLICK = True
ENABLE_RIGHT_CLICK = True
ENABLE_MIDDLE_CLICK = True
ENABLE_DOUBLE_CLICK = True
ENABLE_PINCH_DRAG = False       # Default drag is fist-drag; pinch is click-only unless enabled
ENABLE_FIST_DRAG = True
ENABLE_SCROLL = True
ENABLE_PALM_PAUSE = True
ENABLE_VOLUME = True
ENABLE_ZOOM = True
ENABLE_DRAG_LOCK = True
ENABLE_WINDOW_SWITCH = True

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
PRIMARY_LANDMARK_COLOR = (0, 255, 180)
PRIMARY_CONNECTION_COLOR = (255, 255, 255)
SECONDARY_LANDMARK_COLOR = (255, 180, 0)
SECONDARY_CONNECTION_COLOR = (200, 220, 255)
BOX_COLOR_ACTIVE = (0, 220, 120)
BOX_COLOR_PAUSED = (0, 165, 255)
