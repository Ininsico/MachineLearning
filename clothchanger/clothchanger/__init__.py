"""ClothChanger - live virtual try-on.

Real-time garment try-on from a webcam or video source, with a pluggable model
layer (Ultralytics YOLO preferred, torchvision fallback) and a browser UI.
"""

__version__ = "1.0.0"

from .config import Config, load_config

__all__ = ["Config", "load_config", "__version__"]


def quiet_opencv(level: int = 2) -> None:
    """Silence OpenCV's chatter about camera backends that do not exist.

    Probing camera indexes emits 'VIDEOIO(DSHOW): ... can't be used to capture by
    index' for every absent device. Real errors are still reported.
    """
    try:
        import cv2

        cv2.setLogLevel(level)
    except Exception:
        try:
            import cv2

            cv2.utils.logging.setLogLevel(level)
        except Exception:
            pass


quiet_opencv()
