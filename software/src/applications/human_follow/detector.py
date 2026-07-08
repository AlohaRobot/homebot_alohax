"""
人体检测器 - 基于YOLO26
使用Ultralytics YOLO库进行人体检测和关键点检测

支持两种模式：
1. 普通人体检测模式（使用detect模型）
2. 关键点检测模式（使用pose模型）- 适合摄像头斜向下只能看到腿部的场景
"""
from typing import List, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from common.logging import get_logger

logger = get_logger(__name__)

# COCO关键点索引（用于腿部检测）
COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

# 腿部关键点索引
LEG_KEYPOINTS = {
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
    "left_hip": 11,
    "right_hip": 12
}


@dataclass
class Detection:
    """检测结果数据结构"""
    bbox: Tuple[int, int, int, int]  # [x1, y1, x2, y2]
    confidence: float                # 置信度 0-1
    class_id: int                    # 类别ID (person=0)
    class_name: str                  # 类别名称
    keypoints: Optional[np.ndarray] = None  # 关键点数组 (17x3: x, y, confidence)
    
    @property
    def center(self) -> Tuple[int, int]:
        """计算检测框中心点"""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)
    
    @property
    def area(self) -> int:
        """计算检测框面积"""
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)
    
    @property
    def width(self) -> int:
        """检测框宽度"""
        return self.bbox[2] - self.bbox[0]
    
    @property
    def height(self) -> int:
        """检测框高度"""
        return self.bbox[3] - self.bbox[1]
    
    def get_leg_center(self) -> Optional[Tuple[int, int]]:
        """
        基于腿部关键点计算中心点
        
        用于摄像头斜向下只能看到腿部的场景
        
        Returns:
            (cx, cy): 腿部中心点，如果没有检测到腿部关键点返回None
        """
        if self.keypoints is None:
            return None
        
        leg_points = []
        for key, idx in LEG_KEYPOINTS.items():
            if idx < len(self.keypoints):
                x, y, conf = self.keypoints[idx]
                if conf > 0.5:  # 关键点置信度阈值
                    leg_points.append((int(x), int(y)))
        
        if len(leg_points) >= 2:
            # 计算腿部关键点的中心点
            xs = [p[0] for p in leg_points]
            ys = [p[1] for p in leg_points]
            return (sum(xs) // len(xs), sum(ys) // len(ys))
        
        return None
    
    def has_leg_detection(self) -> bool:
        """判断是否检测到腿部关键点"""
        if self.keypoints is None:
            return False
        
        for key, idx in LEG_KEYPOINTS.items():
            if idx < len(self.keypoints):
                if self.keypoints[idx][2] > 0.5:
                    return True
        
        return False


class HumanDetector:
    """
    人体检测器 - 使用YOLO26
    
    支持YOLO26、YOLO11、YOLOv8等系列模型
    自动处理模型下载和加载
    
    支持两种检测模式：
    1. detect模式：标准人体检测
    2. pose模式：人体关键点检测（适合摄像头斜向下只能看到腿部的场景）
    """
    
    # COCO数据集人体类别ID
    PERSON_CLASS_ID = 0
    PERSON_CLASS_NAME = "person"
    
    def __init__(self, 
                 model_path: str = "models/yolo26n.pt",
                 conf_threshold: float = 0.5,
                 inference_size: int = 320,
                 use_half: bool = False,
                 device: str = "cpu",
                 use_pose_model: bool = False):
        """
        初始化人体检测器
        
        Args:
            model_path: YOLO模型文件路径
            conf_threshold: 检测置信度阈值
            inference_size: 推理输入尺寸
            use_half: 是否使用FP16半精度
            device: 计算设备 (auto/cpu/cuda/mps)
            use_pose_model: 是否使用pose模型进行关键点检测
        """
        self.model_path = self._resolve_model_path(model_path)
        self.conf_threshold = conf_threshold
        self.inference_size = inference_size
        self.use_half = use_half
        self.device = device
        self.use_pose_model = use_pose_model
        
        self._model = None
        self._initialized = False
        
        logger.info(f"HumanDetector初始化:")
        logger.info(f"  模型路径: {self.model_path}")
        logger.info(f"  置信度阈值: {conf_threshold}")
        logger.info(f"  推理尺寸: {inference_size}x{inference_size}")
        logger.info(f"  半精度: {use_half}")
        logger.info(f"  设备: {device}")
        logger.info(f"  使用关键点检测: {use_pose_model}")
    
    def _resolve_model_path(self, model_path: str) -> Path:
        """
        解析模型路径，支持相对路径和绝对路径
        
        优先检查以下位置：
        1. 当前工作目录下的模型路径
        2. 项目根目录下的 models/ 目录
        3. src 目录同级的 models/ 目录
        """
        path = Path(model_path)
        
        if path.is_absolute():
            return path
        
        if path.exists():
            return path.resolve()
        
        # 尝试项目根目录下的 models/ 目录
        src_dir = Path(__file__).resolve().parent.parent.parent
        project_root = src_dir.parent
        models_dir = project_root / "models"
        candidate_path = models_dir / path.name
        
        if candidate_path.exists():
            return candidate_path
        
        return path
    
    def _load_model(self) -> bool:
        """加载YOLO模型"""
        try:
            from ultralytics import YOLO
        except ImportError:
            logger.error("未安装ultralytics库，请运行: pip install ultralytics")
            return False
        
        # 根据模式确定任务类型
        task = "pose" if self.use_pose_model else "detect"
        
        # 检查模型文件是否存在
        if not self.model_path.exists():
            logger.warning(f"模型文件不存在: {self.model_path}")
            logger.info("尝试自动下载模型...")
            
            # 尝试使用ultralytics自动下载
            try:
                model_name = self.model_path.name
                self._model = YOLO(model_name, task=task)
                logger.info(f"✓ 自动下载并加载模型: {model_name} (task={task})")
                self._initialized = True
                return True
            except Exception as e:
                logger.error(f"自动下载失败: {e}")
                logger.info("请手动下载模型或运行: python tools/download_models.py")
                return False
        
        # 加载本地模型
        try:
            self._model = YOLO(str(self.model_path), task=task)
            logger.info(f"✓ 加载本地模型: {self.model_path} (task={task})")
            self._initialized = True
            return True
        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            return False
    
    def initialize(self) -> bool:
        """初始化检测器"""
        if self._initialized:
            return True
        return self._load_model()
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        检测图像中的人体
        
        Args:
            frame: OpenCV图像 (BGR格式)
            
        Returns:
            List[Detection]: 检测结果列表（包含关键点信息）
        """
        if not self._initialized:
            if not self.initialize():
                return []
        
        if frame is None or frame.size == 0:
            logger.warning("输入图像为空")
            return []
        
        try:
            # 运行YOLO推理
            results = self._model(
                frame,
                conf=self.conf_threshold,
                classes=[self.PERSON_CLASS_ID],  # 只检测人体
                imgsz=self.inference_size,
                half=self.use_half,
                device=self.device,
                verbose=False  # 禁用ultralytics的默认输出
            )
            
            # 解析结果
            detections = []
            for result in results:
                if result.boxes is None:
                    continue
                    
                # 获取关键点（如果是pose模型）
                keypoints_data = None
                if self.use_pose_model and result.keypoints is not None:
                    keypoints_data = result.keypoints.data.cpu().numpy()
                
                for i, box in enumerate(result.boxes):
                    # 获取坐标
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    
                    # 获取该检测框对应的关键点
                    keypoints = None
                    if keypoints_data is not None and i < len(keypoints_data):
                        keypoints = keypoints_data[i]
                    
                    detection = Detection(
                        bbox=(x1, y1, x2, y2),
                        confidence=conf,
                        class_id=cls_id,
                        class_name=self.PERSON_CLASS_NAME,
                        keypoints=keypoints
                    )
                    detections.append(detection)
            
            return detections
            
        except Exception as e:
            logger.error(f"检测失败: {e}")
            return []
    
    def detect_and_draw(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Detection]]:
        """
        检测并在图像上绘制结果
        
        Args:
            frame: 输入图像
            
        Returns:
            (绘制后的图像, 检测结果列表)
        """
        import cv2
        
        detections = self.detect(frame)
        output = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cx, cy = det.center
            
            # 绘制检测框
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # 绘制中心点
            cv2.circle(output, (cx, cy), 4, (0, 0, 255), -1)
            
            # 绘制腿部关键点（如果有）
            if det.keypoints is not None:
                # 绘制所有关键点
                for i, (px, py, pconf) in enumerate(det.keypoints):
                    if pconf > 0.5:
                        px, py = int(px), int(py)
                        # 腿部关键点用黄色标记
                        if i in LEG_KEYPOINTS.values():
                            cv2.circle(output, (px, py), 5, (0, 255, 255), -1)
                        else:
                            cv2.circle(output, (px, py), 3, (255, 0, 255), -1)
                
                # 绘制腿部中心点（如果有）
                leg_center = det.get_leg_center()
                if leg_center:
                    cv2.circle(output, leg_center, 6, (0, 255, 255), -1)
                    cv2.putText(output, "Leg", (leg_center[0] + 10, leg_center[1]),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            
            # 绘制标签
            label = f"{det.class_name}: {det.confidence:.2f}"
            if det.has_leg_detection():
                label += " (Leg)"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            label_y = max(y1 - 10, label_size[1] + 10)
            
            cv2.rectangle(output, 
                         (x1, label_y - label_size[1] - 5),
                         (x1 + label_size[0], label_y + 5),
                         (0, 255, 0), -1)
            cv2.putText(output, label, (x1, label_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # 绘制检测数量
        info_text = f"Detections: {len(detections)}"
        if self.use_pose_model:
            info_text += " (Pose Mode)"
        cv2.putText(output, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return output, detections
    
    def get_model_info(self) -> dict:
        """获取模型信息"""
        if not self._initialized:
            return {"status": "not_loaded"}
        
        try:
            info = {
                "status": "loaded",
                "model_name": getattr(self._model, 'model_name', 'unknown'),
                "task": getattr(self._model, 'task', 'unknown'),
            }
            
            # 尝试获取模型参数数量
            if hasattr(self._model, 'model') and hasattr(self._model.model, 'parameters'):
                params = sum(p.numel() for p in self._model.model.parameters())
                info["parameters"] = f"{params / 1e6:.2f}M"
            
            return info
        except Exception as e:
            return {"status": "error", "error": str(e)}
    
    def release(self):
        """释放资源"""
        self._model = None
        self._initialized = False
        logger.info("HumanDetector已释放")


# 简单的测试代码
if __name__ == "__main__":
    import cv2
    
    # 初始化检测器
    detector = HumanDetector(
        model_path="models/yolo26n.pt",
        conf_threshold=0.5,
        inference_size=320,
        device='cpu',
        use_half=True
    )
    
    if not detector.initialize():
        logger.error("检测器初始化失败")
        exit(1)
    
    # 打印模型信息
    info = detector.get_model_info()
    logger.info(f"模型信息: {info}")
    
    # 测试摄像头
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    logger.info("按 'q' 退出测试")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 检测并绘制
        output, detections = detector.detect_and_draw(frame)
        
        # 显示结果
        cv2.imshow("Human Detection (YOLO26)", output)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    detector.release()
