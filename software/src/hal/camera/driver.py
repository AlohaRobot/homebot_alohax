"""Camera driver implementation using OpenCV - AlohaX头部摄像头"""

import cv2
from common.logging import get_logger

logger = get_logger(__name__)


class CameraDriver:
    def __init__(self, device=None):
        """
        Open the camera device.
        
        Args:
            device: 摄像头设备路径（如 "/dev/cam_head"）或设备ID（如 0）。
                    默认为 None，将优先尝试 "/dev/cam_head"，失败后回退到设备ID 0。
        """
        self._device = device
        
        if device is None:
            self._device = "/dev/cam_head"
        
        self._cap = self._open_camera(self._device)
        
        if not self._cap.isOpened():
            logger.error(f"failed to open camera device: {self._device}")
            raise RuntimeError(f"Camera {self._device} open failed")
        
        logger.info(f"AlohaX cam_head opened on device: {self._device}")

    def _open_camera(self, device) -> cv2.VideoCapture:
        """
        打开摄像头，支持设备路径和设备ID两种方式。
        
        Args:
            device: 设备路径字符串或设备ID整数
        
        Returns:
            cv2.VideoCapture 对象
        """
        cap = None
        
        if isinstance(device, str):
            try:
                cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
                if cap.isOpened():
                    return cap
                logger.warning(f"Failed to open camera via V4L2: {device}, trying CAP_ANY")
                cap.release()
            except Exception as e:
                logger.warning(f"V4L2 open failed: {e}, trying fallback")
            
            cap = cv2.VideoCapture(device)
            if cap.isOpened():
                return cap
            
            try:
                device_id = int(device)
                logger.info(f"Attempting to open as device ID: {device_id}")
                cap = cv2.VideoCapture(device_id)
                if cap.isOpened():
                    return cap
            except ValueError:
                pass
        
        elif isinstance(device, int):
            cap = cv2.VideoCapture(device)
            if cap.isOpened():
                return cap
        
        if cap is not None:
            cap.release()
        
        return cv2.VideoCapture()

    def capture_frame(self):
        """Capture a single frame and return as numpy array (BGR)."""
        if self._cap is None:
            raise RuntimeError("camera not initialized")
        ret, frame = self._cap.read()
        if not ret:
            logger.warning("failed to read frame")
            return None
        logger.debug("captured frame")
        return frame

    def release(self):
        """Release the camera resource."""
        if self._cap:
            self._cap.release()
            self._cap = None
            logger.info("camera released")
