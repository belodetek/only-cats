"""config class"""

import ipaddress
import os
import random
from pathlib import Path


def _read_balena_metadata() -> tuple[str, str]:
    """Read version and repository URL from balena.yml if present."""
    version = "0.0.0"
    repository_url = ""
    balena_file = Path(__file__).resolve().parent.parent / "balena.yml"
    if balena_file.is_file():
        in_repository = False
        for line in balena_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("version:"):
                version = stripped.split(":", 1)[1].strip().strip("'\"")
            elif stripped == "repository:":
                in_repository = True
            elif in_repository and stripped.startswith("url:"):
                repository_url = stripped.split(":", 1)[1].strip().strip("'\"")
                in_repository = False
    return version, repository_url


def _parse_stage1_classes(raw: str) -> dict[int, str]:
    """Parse comma-separated 'id:name' pairs (e.g. '15:cat,16:dog') into a dict."""
    mapping: dict[int, str] = {}
    for entry in raw.split(","):
        item = entry.strip()
        if not item:
            continue
        cls_part, sep, name_part = item.partition(":")
        cls_id = int(cls_part.strip())
        mapping[cls_id] = (
            name_part.strip() if sep and name_part.strip() else str(cls_id)
        )
    return mapping


level: str = os.getenv("LOG_LEVEL", "INFO")
app_name: str = os.getenv("APP_NAME", "iwatch-ulock")
_DEFAULT_VERSION, _DEFAULT_REPO_URL = _read_balena_metadata()
app_version: str = os.getenv("APP_VERSION", _DEFAULT_VERSION).strip()
repo_url: str = os.getenv("REPO_URL", _DEFAULT_REPO_URL).strip()


# Reolink camera settings
# 1. enable HTTPS in the mobile app
# 2. turn off "Enable UID" under Network/Advanced for privacy (disables mobile app access)
# 3. Surveillance/push: set Webhook URL on 'ANIMAL' events
#    e.g. http://<fast-api-ip-host-or-fqdn>:8000/webhook/reolink?secret={{WEBHOOK_SECRET}}
camera_url: str = os.getenv(
    "CAMERA_URL"
)  # http(s)://10.42.84.168 (resolved from client request and assumes HTTPS, if unset)
camera_user: str = os.getenv(
    "CAMERA_USER", "admin"
)  # recommend creating a read-only user
camera_password: str = os.getenv("CAMERA_PASSWORD")
camera_channel = int(os.getenv("CAMERA_CHANNEL", "0"))
camera_networks: str = os.getenv(
    "CAMERA_NETWORKS", "172.16.0.0/12,10.0.0.0/8,192.168.0.0/16"
)
camera_networks = {
    ipaddress.ip_network(item.strip())
    for item in camera_networks.split(",")
    if item.strip()
}
webhook_secret: str = os.getenv("WEBHOOK_SECRET")
# on top of Reolink webhook event filtering
allowed_alarm_types: set[str] = {
    item.strip().upper()
    for item in os.getenv("ALLOWED_ALARM_TYPES", "ANIMAL,TEST").split(",")
    if item.strip()
}

cat_model_weights_path: str = os.getenv(
    "CAT_MODEL_WEIGHTS_PATH", "weights/yolo26s_int8_openvino_model"
)
cat_conf_threshold: float = float(os.getenv("CAT_CONF_THRESHOLD", "0.20"))
# MS COCO class IDs/names for Stage 1 animal ROI gating (15=cat, 16=dog)
stage1_classes: dict[int, str] = _parse_stage1_classes(
    os.getenv("STAGE1_CLASSES", "15:cat,16:dog")
)
model_weights_path: str = os.getenv("MODEL_WEIGHTS_PATH", "weights/best_openvino_model")
data_root: str = os.getenv("DATA_DIR", "/data")
images_dir = os.path.join(data_root, os.getenv("IMAGES_DIR", "images"))
labels_dir = os.path.join(data_root, os.getenv("LABELS_DIR", "labels"))
# set to capture training data
in_training = os.getenv("IN_TRAINING", "false").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
conf_threshold: float = float(os.getenv("CONF_THRESHOLD", "0.55"))
target_classes: str = os.getenv("TARGET_CLASSES", "prey")
target_classes = {item.strip() for item in target_classes.split(",") if item.strip()}
# 60–100 is a typical threshold for 640px/1080p cat-flap snapshots
min_blur_variance = float(os.getenv("MIN_BLUR_VARIANCE", "65.0"))

# Seeed XIAO ESP32-C3: esp32c3
# Seeed XIAO ESP32-S3: esp32s3
# Seeed XIAO ESP32-C6: esp32c6
esp_chip: str = os.getenv("ESP_CHIP", "esp32c6")
esp_flash_baud = int(os.getenv("ESP_FLASH_BAUD", "460800"))
firmware_bin_path: str = os.getenv("FIRMWARE_BIN_PATH", "flash/firmware_sketch.ino.bin")
serial_port: str = os.getenv("SERIAL_PORT", "/dev/ttyACM0")
baud_rate = int(os.getenv("BAUD_RATE", "115200"))
command_interval_sec = float(os.getenv("COMMAND_INTERVAL_SEC", "1.0"))
enable_animal_prelock: bool = os.getenv(
    "ENABLE_ANIMAL_PRELOCK", "true"
).strip().lower() in ("1", "true", "yes", "on")
animal_prelock_duration_sec = float(os.getenv("ANIMAL_PRELOCK_DURATION_SEC", "15.0"))
animal_prelock_cooldown_sec: float = float(
    os.getenv("ANIMAL_PRELOCK_COOLDOWN_SEC", "60.0")
)
lockout_duration_sec = float(os.getenv("LOCKOUT_DURATION_SEC", "300.0"))
serial_reconnect_base_delay_sec = float(
    os.getenv("SERIAL_RECONNECT_BASE_DELAY_SEC", "1.0")
)
serial_reconnect_max_delay_sec = float(
    os.getenv("SERIAL_RECONNECT_MAX_DELAY_SEC", "30.0")
)

# Kibblenetes API: https://github.com/belodetek/pet-a-manger
dispenser_url = os.getenv("DISPENSER_URL", "").strip()
dispenser_user: str = os.getenv("DISPENSER_USER")
dispenser_password: str = os.getenv("DISPENSER_PASSWORD")
dispenser_side: str = os.getenv("DISPENSER_SIDE", random.choice(("left", "right")))
dispenser_runsecs = float(os.getenv("DISPENSER_RUNSECS", "0.2"))

# notifications
signal_api_url = os.getenv("SIGNAL_API_URL", "http://signal-api:8080").rstrip("/")
signal_sender = os.getenv("SIGNAL_SENDER", "").strip()
signal_recipients = [
    r.strip() for r in os.getenv("SIGNAL_RECIPIENTS", "").split(",") if r.strip()
]
