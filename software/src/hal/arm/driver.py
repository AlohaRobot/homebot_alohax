"""
机械臂驱动 - 基于飞特 ST3215 舵机
实现AlohaX SO101左臂的位置控制

机械臂关节定义 (6DOF):
    J1: 基座旋转 (shoulder_pan) - ID1
    J2: 肩关节 (shoulder_lift) - ID2
    J3: 肘关节 (elbow_flex) - ID3
    J4: 腕关节屈伸 (wrist_flex) - ID4
    J5: 腕关节旋转 (wrist_roll) - ID5
    J6: 夹爪 (gripper) - ID6

参考校准文件: /home/seeed/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/arml.json
"""
import json
import os
import time
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field

from ..ftservo_driver import FTServoBus, ServoConfig, ServoState


# 默认校准文件路径
DEFAULT_CALIBRATION_FILE = "/home/seeed/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/arml.json"


def load_calibration(filepath: str = DEFAULT_CALIBRATION_FILE) -> Optional[Dict]:
    """
    加载机械臂校准文件

    Args:
        filepath: 校准文件路径

    Returns:
        校准数据字典或None
    """
    if not os.path.exists(filepath):
        print(f"[Arm] Calibration file not found: {filepath}")
        return None

    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"[Arm] Failed to load calibration file: {e}")
        return None


@dataclass
class ArmJointCalibration:
    """单个关节的校准数据"""
    servo_id: int
    homing_offset: int
    range_min: int
    range_max: int
    drive_mode: int = 0


@dataclass
class ArmConfig:
    """机械臂配置 - AlohaX SO101左臂"""

    calibration_file: str = DEFAULT_CALIBRATION_FILE

    joint_ids: Dict[str, int] = field(default_factory=lambda: {
        "base": 1,          # shoulder_pan
        "shoulder": 2,      # shoulder_lift
        "elbow": 3,         # elbow_flex
        "wrist_flex": 4,    # wrist_flex
        "wrist_roll": 5,    # wrist_roll
        "gripper": 6,       # gripper
    })

    joint_limits: Dict[str, Tuple[int, int]] = field(default_factory=lambda: {
        "base": (-180, 180),
        "shoulder": (-90, 90),
        "elbow": (-120, 120),
        "wrist_flex": (-90, 90),
        "wrist_roll": (-180, 180),
        "gripper": (0, 100),
    })

    default_speed: int = 1000
    default_acc: int = 50

    home_position: Dict[str, int] = field(default_factory=lambda: {
        "base": 0,
        "shoulder": 0,
        "elbow": 90,
        "wrist_flex": 0,
        "wrist_roll": 0,
        "gripper": 50,
    })

    port: str = "/dev/so101_L"
    baudrate: int = 1000000

    angle_offset: int = 2048
    angle_scale: float = 4096 / 360

    _calibration: Optional[Dict] = None
    _joint_calibrations: Dict[str, ArmJointCalibration] = field(default_factory=dict)

    def load_calibration_data(self) -> None:
        """加载校准文件并解析关节校准数据"""
        self._calibration = load_calibration(self.calibration_file)
        if self._calibration is None:
            return

        mapping = {
            "shoulder_pan": "base",
            "shoulder_lift": "shoulder",
            "elbow_flex": "elbow",
            "wrist_flex": "wrist_flex",
            "wrist_roll": "wrist_roll",
            "gripper": "gripper",
        }

        for aloha_joint, our_joint in mapping.items():
            if aloha_joint in self._calibration:
                data = self._calibration[aloha_joint]
                self._joint_calibrations[our_joint] = ArmJointCalibration(
                    servo_id=data.get("id", 0),
                    homing_offset=data.get("homing_offset", 0),
                    range_min=data.get("range_min", 0),
                    range_max=data.get("range_max", 4095),
                    drive_mode=data.get("drive_mode", 0),
                )
                self.joint_ids[our_joint] = data.get("id", self.joint_ids.get(our_joint))

    def get_joint_calibration(self, joint_name: str) -> Optional[ArmJointCalibration]:
        """获取关节校准数据"""
        if not self._joint_calibrations:
            self.load_calibration_data()
        return self._joint_calibrations.get(joint_name)


class ArmDriver:
    """
    机械臂驱动器 - AlohaX SO101左臂
    控制6关节机械臂的位置
    """

    def __init__(self, config: Optional[ArmConfig] = None, bus: Optional[FTServoBus] = None):
        """
        初始化机械臂驱动

        Args:
            config: 机械臂配置（支持全局配置或本地配置）
            bus: 外部传入的舵机总线实例（用于共享串口），为None则自己创建
        """
        self.config = config or ArmConfig()
        self.config.load_calibration_data()

        if hasattr(self.config, 'serial_port'):
            self._port = self.config.serial_port
        else:
            self._port = self.config.port

        if hasattr(self.config, 'baudrate'):
            self._baudrate = self.config.baudrate
        else:
            self._baudrate = 1000000

        if hasattr(self.config, 'joint_ids') and isinstance(self.config.joint_ids, dict):
            self._joint_ids = self.config.joint_ids
        else:
            self._joint_ids = {
                "base": getattr(self.config, 'base_id', 1),
                "shoulder": getattr(self.config, 'shoulder_id', 2),
                "elbow": getattr(self.config, 'elbow_id', 3),
                "wrist_flex": getattr(self.config, 'wrist_flex_id', 4),
                "wrist_roll": getattr(self.config, 'wrist_roll_id', 5),
                "gripper": getattr(self.config, 'gripper_id', 6),
            }

        if hasattr(self.config, 'home_position') and isinstance(self.config.home_position, dict):
            self._home_position = self.config.home_position
        elif hasattr(self.config, 'rest_position') and isinstance(self.config.rest_position, dict):
            self._home_position = self.config.rest_position
        else:
            self._home_position = {
                "base": 0,
                "shoulder": 0,
                "elbow": 90,
                "wrist_flex": 0,
                "wrist_roll": 0,
                "gripper": 50,
            }

        if bus is not None:
            self.bus = bus
            self._shared_bus = True
        else:
            self.bus = FTServoBus(self._port, self._baudrate)
            self._shared_bus = False

        self._current_angles: Dict[str, float] = {}

        self._gripper_open = False

        self._initialized = False

    def initialize(self, auto_home: bool = False) -> bool:
        """
        初始化机械臂
        - 连接串口（仅独立模式）
        - 设置位置模式
        - 使能扭矩
        - 读取当前位置
        - 可选：移动到初始位置
        """
        print(f"[Arm] Initializing AlohaX SO101 left arm... (auto_home={auto_home})")

        if self._shared_bus:
            if not self.bus.is_connected():
                print("[Arm] Shared bus not connected")
                return False
            print("[Arm] Using shared servo bus")
        else:
            if not self.bus.connect():
                print("[Arm] Failed to connect to servo bus")
                return False

        self.bus.torque_enable()
        time.sleep(0.1)

        self._read_current_positions()

        if auto_home:
            self.move_to_home()
        else:
            print(f"[Arm] 保持当前位置，不自动复位")
            print(f"[Arm] 当前角度: {self._current_angles}")

        self._initialized = True
        print(f"[Arm] Initialized with joints: {list(self._joint_ids.keys())}")
        return True

    def _read_current_positions(self) -> None:
        """读取当前所有关节位置"""
        positions = self.bus.sync_read_positions(list(self._joint_ids.values()))
        for joint_name, servo_id in self._joint_ids.items():
            if servo_id in positions:
                angle = self._pos_to_angle(positions[servo_id], joint_name)
                self._current_angles[joint_name] = angle
            else:
                self._current_angles[joint_name] = self._home_position.get(joint_name, 0)

    def _get_angle_offset(self, joint_name: str = "") -> int:
        """获取角度偏移量（考虑校准数据）

        homing_offset 已经写入舵机硬件，舵机报告的 Present_Position 已经是
        Actual_Position - Homing_Offset。因此校准后零点就对应 2048，
        不需要再加 homing_offset。
        """
        # 校准后零点固定为2048，因为homing_offset已写入硬件
        return 2048

    def _get_angle_scale(self) -> float:
        """获取角度缩放系数"""
        return getattr(self.config, 'angle_scale', 4096 / 360)

    def _angle_to_pos(self, angle: float, joint_name: str = "") -> int:
        """
        将角度转换为舵机位置值

        Args:
            angle: 角度（度），0为中立位置
            joint_name: 关节名称（用于应用校准偏移）

        Returns:
            位置值 (0-4095)
        """
        offset = self._get_angle_offset(joint_name)
        scale = self._get_angle_scale()
        pos = int(offset + angle * scale)

        calib = self.config.get_joint_calibration(joint_name)
        if calib is not None:
            pos = max(calib.range_min, min(calib.range_max, pos))
        else:
            pos = max(0, min(4095, pos))

        return pos

    def _pos_to_angle(self, pos: int, joint_name: str = "") -> float:
        """
        将舵机位置值转换为角度（考虑校准偏移）
        """
        offset = self._get_angle_offset(joint_name)
        scale = self._get_angle_scale()
        return (pos - offset) / scale

    def _get_joint_limits(self) -> Dict[str, Tuple[int, int]]:
        """获取关节角度限制"""
        if hasattr(self.config, 'joint_limits') and isinstance(self.config.joint_limits, dict):
            return self.config.joint_limits
        return {
            "base": (-180, 180),
            "shoulder": (-90, 90),
            "elbow": (-120, 120),
            "wrist_flex": (-90, 90),
            "wrist_roll": (-180, 180),
            "gripper": (0, 100),
        }

    def _clamp_angle(self, joint_name: str, angle: float) -> float:
        """限制关节角度在有效范围内"""
        limits = self._get_joint_limits()
        if joint_name in limits:
            min_angle, max_angle = limits[joint_name]
            return max(min_angle, min(max_angle, angle))
        return angle

    def set_joint_angle(self, joint_name: str, angle: float,
                        speed: Optional[int] = None,
                        wait: bool = False) -> bool:
        """
        设置单个关节角度

        Args:
            joint_name: 关节名称
            angle: 目标角度（度）
            speed: 运动速度，None使用默认值
            wait: 是否等待运动完成

        Returns:
            是否设置成功
        """
        if not self._initialized:
            print("[Arm] Not initialized")
            return False

        if joint_name not in self._joint_ids:
            print(f"[Arm] Unknown joint: {joint_name}")
            return False

        angle = self._clamp_angle(joint_name, angle)

        servo_id = self._joint_ids[joint_name]

        position = self._angle_to_pos(angle, joint_name)

        if speed is None:
            speed = getattr(self.config, 'default_speed', 1000)

        success = self.bus.write_position(
            servo_id, position, speed, getattr(self.config, 'default_acc', 50)
        )

        if success:
            self._current_angles[joint_name] = angle

        if wait:
            self._wait_for_move(servo_id, position)

        return success

    def set_joint_angles(self, angles: Dict[str, float],
                         speed: Optional[int] = None,
                         wait: bool = False) -> bool:
        """
        同时设置多个关节角度 - 使用批量写入优化性能

        Args:
            angles: {joint_name: angle, ...}
            speed: 运动速度
            wait: 是否等待运动完成
        """
        if not self._initialized:
            return False

        if speed is None:
            speed = self.config.default_speed

        positions = {}
        servo_targets = []

        for joint_name, angle in angles.items():
            if joint_name not in self._joint_ids:
                print(f"[Arm] Unknown joint: {joint_name}")
                continue

            angle = self._clamp_angle(joint_name, angle)

            servo_id = self._joint_ids[joint_name]
            position = self._angle_to_pos(angle, joint_name)

            positions[servo_id] = (position, speed, getattr(self.config, 'default_acc', 50))
            servo_targets.append((servo_id, position))
            self._current_angles[joint_name] = angle

        all_success = True
        if positions:
            all_success = self.bus.sync_write_positions(positions)
            if not all_success:
                print(f"[Arm] Batch write failed for {len(positions)} servos")

        if wait and servo_targets:
            time.sleep(0.1)
            for servo_id, target_pos in servo_targets:
                self._wait_for_move(servo_id, target_pos)

        return all_success

    def move_to_home(self, speed: Optional[int] = None) -> bool:
        """移动到初始位置"""
        print("[Arm] Moving to home position...")
        return self.set_joint_angles(self._home_position, speed, wait=True)

    def set_gripper(self, open_amount: float, speed: Optional[int] = None) -> bool:
        """
        控制夹爪

        Args:
            open_amount: 开合程度 (0.0-1.0)，0=完全关闭，1=完全打开
        """
        if "gripper" not in self._joint_ids:
            print("[Arm] No gripper configured")
            return False

        limits = self._get_joint_limits()
        min_angle, max_angle = limits.get("gripper", (0, 100))

        target_angle = min_angle + open_amount * (max_angle - min_angle)

        return self.set_joint_angle("gripper", target_angle, speed)

    def open_gripper(self, speed: Optional[int] = None) -> bool:
        """打开夹爪"""
        success = self.set_gripper(1.0, speed)
        if success:
            self._gripper_open = True
        return success

    def close_gripper(self, speed: Optional[int] = None) -> bool:
        """关闭夹爪"""
        success = self.set_gripper(0.0, speed)
        if success:
            self._gripper_open = False
        return success

    def _wait_for_move(self, servo_id: int, target_position: int,
                        timeout: float = 5.0, tolerance: int = 20) -> bool:
        """
        等待舵机运动到目标位置

        Args:
            servo_id: 舵机ID
            target_position: 目标位置值
            timeout: 超时时间（秒）
            tolerance: 位置容差（编码值）

        Returns:
            是否成功到达目标位置
        """
        start_time = time.time()
        while time.time() - start_time < timeout:
            current_pos = self.bus.read_position(servo_id)
            if current_pos is not None:
                if abs(current_pos - target_position) <= tolerance:
                    return True
            time.sleep(0.05)
        return False

    def get_joint_angle(self, joint_name: str) -> Optional[float]:
        """获取当前关节角度"""
        if joint_name not in self._joint_ids:
            return None

        if joint_name in self._current_angles:
            return self._current_angles[joint_name]

        servo_id = self._joint_ids[joint_name]
        pos = self.bus.read_position(servo_id)
        if pos is not None:
            angle = self._pos_to_angle(pos, joint_name)
            self._current_angles[joint_name] = angle
            return angle

        return None

    def get_all_joint_angles(self) -> Dict[str, float]:
        """获取所有关节当前角度"""
        self._read_current_positions()
        return self._current_angles.copy()

    def get_joint_states(self) -> Dict[str, Optional[ServoState]]:
        """获取所有关节状态"""
        states = {}
        for joint_name, servo_id in self._joint_ids.items():
            states[joint_name] = self.bus.get_state(servo_id)
        return states

    def enable_torque(self) -> bool:
        """使能所有关节扭矩"""
        return self.bus.torque_enable()

    def disable_torque(self) -> bool:
        """失能所有关节扭矩（可手动掰动）"""
        return self.bus.torque_disable()

    def emergency_stop(self) -> None:
        """紧急停止"""
        print("[Arm] Emergency stop!")
        self.disable_torque()

    def close(self) -> None:
        """关闭机械臂驱动"""
        if not self._initialized:
            return
        print("[Arm] Closing...")
        self.move_to_home()
        time.sleep(0.5)
        self.disable_torque()
        time.sleep(0.1)
        if not self._shared_bus:
            self.bus.disconnect()
        self._initialized = False
        print("[Arm] Closed")


class ArmKinematics:
    """
    机械臂运动学工具类
    提供正逆运动学计算（简化版，针对AlohaX SO101左臂）
    """

    def __init__(self, link_lengths: List[float] = None):
        """
        初始化运动学

        Args:
            link_lengths: 连杆长度 [L1, L2, L3, ...] (m)
        """
        self.link_lengths = link_lengths or [0.115, 0.130, 0.08]

    def forward_kinematics(self, joint_angles: List[float]) -> Tuple[float, float, float]:
        """
        正运动学：关节角度 -> 末端位置

        Args:
            joint_angles: [base, shoulder, elbow, wrist_flex, wrist_roll, gripper] (度)

        Returns:
            (x, y, z) 末端位置
        """
        import math

        if len(joint_angles) < 2:
            return (0.0, 0.0, 0.0)

        theta1 = math.radians(joint_angles[0])
        theta2 = math.radians(joint_angles[1])
        theta3 = math.radians(joint_angles[2]) if len(joint_angles) > 2 else 0

        L1, L2, L3 = self.link_lengths[:3]

        x_plane = (L1 * math.cos(theta2) +
                   L2 * math.cos(theta2 + theta3) +
                   L3 * math.cos(theta2 + theta3))
        z_plane = (L1 * math.sin(theta2) +
                   L2 * math.sin(theta2 + theta3) +
                   L3 * math.sin(theta2 + theta3))

        x = x_plane * math.cos(theta1)
        y = x_plane * math.sin(theta1)
        z = z_plane

        return (x, y, z)

    def inverse_kinematics_2dof(self, x: float, z: float) -> Optional[Tuple[float, float]]:
        """
        简化的2DOF逆运动学
        针对 shoulder + elbow 两个关节

        Returns:
            (shoulder_angle, elbow_angle) 或 None（无解）
        """
        import math

        L1, L2 = self.link_lengths[:2]

        d = math.sqrt(x*x + z*z)

        if d > L1 + L2 or d < abs(L1 - L2):
            return None

        cos_elbow = (L1*L1 + L2*L2 - d*d) / (2*L1*L2)
        elbow_angle = math.degrees(math.acos(max(-1, min(1, cos_elbow))))

        alpha = math.atan2(z, x)
        beta = math.acos((d*d + L1*L1 - L2*L2) / (2*d*L1))
        shoulder_angle = math.degrees(alpha + beta)

        return (shoulder_angle, elbow_angle)
