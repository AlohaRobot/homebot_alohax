"""
底盘驱动 - 基于飞特 ST3215 舵机
实现4轮麦克纳姆轮底盘的全向运动控制（AlohaX）

从 configs.config.ChassisConfig 读取配置

参考: /home/seeed/nav_ws/src/mecanum/alohax_mecanum.py
"""
import math
import time
from typing import Dict, List, Optional, Tuple

from ..ftservo_driver import FTServoBus, ServoMode
from configs import ChassisConfig


class ChassisDriver:
    """
    底盘驱动器 - AlohaX麦克纳姆轮4轮全向驱动
    控制4个麦克纳姆轮实现全向移动

    轮子布局（O形配置）：
        FR(9)      FL(10)
           \\      /
            \\    /
             \\  /
        RR(8)  ○  RL(7)
    """

    def __init__(self, config: Optional[ChassisConfig] = None, bus: Optional[FTServoBus] = None):
        """
        初始化底盘驱动

        Args:
            config: 底盘配置，使用默认配置如果为None
            bus: 外部传入的舵机总线实例（用于共享串口），为None则自己创建
        """
        self.config = config or ChassisConfig()

        # 舵机总线 - 支持外部传入（共享模式）或自己创建（独立模式）
        if bus is not None:
            self.bus = bus
            self._shared_bus = True
        else:
            port = getattr(self.config, 'serial_port', None) or getattr(self.config, 'port', '/dev/so101_L')
            self.bus = FTServoBus(port, self.config.baudrate)
            self._shared_bus = False

        # ID映射 - AlohaX bus1驱动轮配置
        # FR: base_right_front = ID9
        # FL: base_left_front = ID10
        # RR: base_right_rear = ID8
        # RL: base_left_rear = ID7
        self.wheel_ids = {
            "left_front": self.config.left_front_id,
            "right_front": self.config.right_front_id,
            "left_rear": self.config.left_rear_id,
            "right_rear": self.config.right_rear_id,
        }

        # 轮子方向符号（AlohaX配置：左轮为负，右轮为正）
        self.wheel_signs = getattr(self.config, 'wheel_signs', {
            "left_front": -1,
            "right_front": 1,
            "left_rear": -1,
            "right_rear": 1,
        })

        # 当前速度状态
        self._current_vx = 0.0
        self._current_vy = 0.0
        self._current_omega = 0.0

        self._initialized = False

    def initialize(self) -> bool:
        """
        初始化底盘
        - 连接串口（仅独立模式）
        - 失能扭矩 → 解锁EPROM → 设置轮式模式 → 使能扭矩
        """
        print("[Chassis] Initializing AlohaX Mecanum Wheel Drive...")

        if self._shared_bus:
            if not self.bus.is_connected():
                print("[Chassis] Shared bus not connected")
                return False
            print("[Chassis] Using shared servo bus")
        else:
            if not self.bus.connect():
                print("[Chassis] Failed to connect to servo bus")
                return False

        # 步骤1: 先失能所有轮子的扭矩（确保可修改EPROM）
        for servo_id in self.wheel_ids.values():
            self.bus.torque_disable(servo_id)
        time.sleep(0.05)

        # 步骤2: 解锁EPROM（SMS_STS_LOCK=55, 写0=解锁）
        for servo_id in self.wheel_ids.values():
            try:
                self.bus.un_lock_eprom(servo_id)
            except Exception:
                pass
        time.sleep(0.02)

        # 步骤3: 设置轮子舵机为轮式模式（容错处理）
        failed_wheels = []
        for wheel_name, servo_id in self.wheel_ids.items():
            ok = self.bus.set_wheel_mode(servo_id)
            if not ok:
                failed_wheels.append(f"{wheel_name}(ID{servo_id})")
            time.sleep(0.01)

        if failed_wheels:
            print(f"[Chassis] Warning: set_wheel_mode failed for: {', '.join(failed_wheels)}")
            print(f"[Chassis]   可能原因: 舵机已处于速度模式 / EPROM被硬件锁定 / 舵机ID不存在")
            print(f"[Chassis]   将尝试继续运行...")

        # 步骤4: 使能扭矩（只针对轮子舵机）
        for servo_id in self.wheel_ids.values():
            self.bus.torque_enable(servo_id)
        time.sleep(0.1)

        # 停止所有轮子
        self.stop()

        self._initialized = True
        print(f"[Chassis] Initialized with wheels: {self.wheel_ids}")
        return True

    def stop(self) -> None:
        """停止底盘运动"""
        self._current_vx = 0.0
        self._current_vy = 0.0
        self._current_omega = 0.0

        for servo_id in self.wheel_ids.values():
            self.bus.write_speed(servo_id, 0)

    def set_velocity(self, vx: float, vy: float, omega: float) -> bool:
        """
        设置底盘速度（麦克纳姆轮逆运动学）

        Args:
            vx: X方向速度（前进为正）(m/s)
            vy: Y方向速度（左移为正）(m/s)
            omega: Z方向角速度（逆时针为正）(rad/s)

        Returns:
            是否设置成功
        """
        if not self._initialized:
            print("[Chassis] Not initialized")
            return False

        # 限制速度范围
        vx = max(-self.config.max_linear_speed, min(self.config.max_linear_speed, vx))
        vy = max(-self.config.max_linear_speed, min(self.config.max_linear_speed, vy))
        omega = max(-self.config.max_angular_speed, min(self.config.max_angular_speed, omega))

        # 保存当前速度
        self._current_vx = vx
        self._current_vy = vy
        self._current_omega = omega

        # 麦克纳姆轮逆运动学
        wheel_speeds = self._inverse_kinematics(vx, vy, omega)

        for wheel_name, servo_id in self.wheel_ids.items():
            speed = wheel_speeds[wheel_name]
            servo_speed = self._wheel_speed_to_servo(speed, wheel_name)
            self.bus.write_speed(servo_id, servo_speed)

        return True

    def _inverse_kinematics(self, vx: float, vy: float, omega: float) -> Dict[str, float]:
        """
        麦克纳姆轮逆运动学
        计算各轮子的角速度 (rad/s)

        布局:
        - FR: front right (ID9)
        - FL: front left (ID10)
        - RR: rear right (ID8)
        - RL: rear left (ID7)

        O形配置的麦克纳姆轮运动学公式（参考 alohax_mecanum.py）：
        w_lf = (v_x - v_y - (L + W) * omega) / r
        w_rf = (v_x + v_y + (L + W) * omega) / r
        w_lr = (v_x + v_y - (L + W) * omega) / r
        w_rr = (v_x - v_y + (L + W) * omega) / r

        其中：
        - L = wheel_base_longitudinal / 2
        - W = wheel_base_lateral / 2
        - r = wheel_radius

        Returns:
            {wheel_name: angular_velocity} 各轮子的角速度 (rad/s)
        """
        L = self.config.wheel_base_longitudinal / 2.0
        W = self.config.wheel_base_lateral / 2.0
        r = self.config.wheel_radius

        w_lf = (vx - vy - (L + W) * omega) / r
        w_rf = (vx + vy + (L + W) * omega) / r
        w_lr = (vx + vy - (L + W) * omega) / r
        w_rr = (vx - vy + (L + W) * omega) / r

        return {
            "left_front": w_lf,
            "right_front": w_rf,
            "left_rear": w_lr,
            "right_rear": w_rr,
        }

    def _wheel_speed_to_servo(self, wheel_speed: float, wheel_name: str) -> int:
        """
        将轮子角速度 (rad/s) 转换为舵机速度值

        参考 alohax_mecanum.py 的 degps_to_raw + BASE_WHEEL_SIGN:
        - ST3215 速度值范围: -32767 ~ 32767
        - STEPS_PER_DEG = 4096.0 / 360.0
        - 左轮方向取反（舵机安装方向镜像）

        Args:
            wheel_speed: 轮子角速度 (rad/s)
            wheel_name: 轮子名称（用于获取方向符号）

        Returns:
            舵机速度值 (-3250 ~ 3250)
        """
        STEPS_PER_DEG = 4096.0 / 360.0

        # 应用轮子方向符号（参考 alohax_mecanum.py BASE_WHEEL_SIGN）
        sign = self.wheel_signs.get(wheel_name, 1)
        degps = math.degrees(wheel_speed) * sign
        mag = int(round(abs(degps) * STEPS_PER_DEG))
        raw = -min(mag, 0x7FFF) if degps < 0 else min(mag, 0x7FFF)

        return max(-3250, min(3250, raw))

    def move_forward(self, distance: float, speed: float = 0.2) -> bool:
        """
        前进指定距离

        Args:
            distance: 距离 (m)，正数前进，负数后退
            speed: 速度 (m/s)
        """
        if distance == 0:
            return True

        direction = 1 if distance > 0 else -1
        duration = abs(distance) / speed

        self.set_velocity(direction * speed, 0, 0)
        time.sleep(duration)
        self.stop()

        return True

    def strafe_left(self, distance: float, speed: float = 0.2) -> bool:
        """
        向左平移指定距离

        Args:
            distance: 距离 (m)，正数向左，负数向右
            speed: 速度 (m/s)
        """
        if distance == 0:
            return True

        direction = 1 if distance > 0 else -1
        duration = abs(distance) / speed

        self.set_velocity(0, direction * speed, 0)
        time.sleep(duration)
        self.stop()

        return True

    def rotate(self, angle_deg: float, angular_speed: float = 90.0) -> bool:
        """
        旋转指定角度

        Args:
            angle_deg: 角度（度），正数逆时针
            angular_speed: 角速度（度/s）
        """
        if angle_deg == 0:
            return True

        direction = 1 if angle_deg > 0 else -1
        omega_rad = math.radians(angular_speed)
        duration = abs(angle_deg) / angular_speed

        self.set_velocity(0, 0, direction * omega_rad)
        time.sleep(duration)
        self.stop()

        return True

    def get_current_velocity(self) -> Tuple[float, float, float]:
        """获取当前速度 (vx, vy, omega)"""
        return (self._current_vx, self._current_vy, self._current_omega)

    def close(self) -> None:
        """关闭底盘驱动"""
        if not self._initialized:
            return
        self.stop()
        time.sleep(0.1)
        self.bus.torque_disable()
        time.sleep(0.1)
        self.bus.disconnect()
        self._initialized = False
        print("[Chassis] Closed")


class MecanumKinematics:
    """
    麦克纳姆轮运动学工具类
    用于速度计算和坐标转换

    参考: /home/seeed/nav_ws/src/mecanum/alohax_mecanum.py
    """

    @staticmethod
    def world_to_robot(vx_world: float, vy_world: float, theta: float) -> Tuple[float, float]:
        """
        将世界坐标系速度转换为机器人坐标系速度

        Args:
            vx_world: 世界坐标系X速度
            vy_world: 世界坐标系Y速度
            theta: 机器人当前朝向（弧度）

        Returns:
            (vx_robot, vy_robot)
        """
        vx_robot = vx_world * math.cos(theta) + vy_world * math.sin(theta)
        vy_robot = -vx_world * math.sin(theta) + vy_world * math.cos(theta)
        return vx_robot, vy_robot

    @staticmethod
    def robot_to_world(vx_robot: float, vy_robot: float, theta: float) -> Tuple[float, float]:
        """
        将机器人坐标系速度转换为世界坐标系速度
        """
        vx_world = vx_robot * math.cos(theta) - vy_robot * math.sin(theta)
        vy_world = vx_robot * math.sin(theta) + vy_robot * math.cos(theta)
        return vx_world, vy_world

    @staticmethod
    def body_to_wheel(vx: float, vy: float, omega: float,
                      wheel_radius: float, wheel_base_lateral: float,
                      wheel_base_longitudinal: float) -> Dict[str, float]:
        """
        麦克纳姆轮逆运动学：机体速度到轮子角速度的转换

        Args:
            vx: 前向速度 (m/s)
            vy: 侧向速度 (m/s)，向左为正
            omega: 角速度 (rad/s)，逆时针为正
            wheel_radius: 轮子半径 (m)
            wheel_base_lateral: 左右轮间距 (m)
            wheel_base_longitudinal: 前后轮间距 (m)

        Returns:
            {wheel_name: angular_velocity} 各轮子角速度 (rad/s)
        """
        L = wheel_base_longitudinal / 2.0
        W = wheel_base_lateral / 2.0
        r = wheel_radius

        w_lf = (vx - vy - (L + W) * omega) / r
        w_rf = (vx + vy + (L + W) * omega) / r
        w_lr = (vx + vy - (L + W) * omega) / r
        w_rr = (vx - vy + (L + W) * omega) / r

        return {
            "left_front": w_lf,
            "right_front": w_rf,
            "left_rear": w_lr,
            "right_rear": w_rr,
        }

    @staticmethod
    def wheel_to_body(wheel_speeds: Dict[str, float],
                      wheel_radius: float, wheel_base_lateral: float,
                      wheel_base_longitudinal: float) -> Tuple[float, float, float]:
        """
        麦克纳姆轮正运动学：轮子角速度到机体速度的转换

        Args:
            wheel_speeds: {wheel_name: angular_velocity} 各轮子角速度 (rad/s)
            wheel_radius: 轮子半径 (m)
            wheel_base_lateral: 左右轮间距 (m)
            wheel_base_longitudinal: 前后轮间距 (m)

        Returns:
            (vx, vy, omega) 机体速度
        """
        L = wheel_base_longitudinal / 2.0
        W = wheel_base_lateral / 2.0
        r = wheel_radius

        w_lf = wheel_speeds.get("left_front", 0)
        w_rf = wheel_speeds.get("right_front", 0)
        w_lr = wheel_speeds.get("left_rear", 0)
        w_rr = wheel_speeds.get("right_rear", 0)

        vx = r * (w_lf + w_rf + w_lr + w_rr) / 4.0
        vy = r * (-w_lf + w_rf + w_lr - w_rr) / 4.0
        omega = r * (-w_lf + w_rf - w_lr + w_rr) / (4.0 * (L + W))

        return vx, vy, omega
