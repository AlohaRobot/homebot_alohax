#!/usr/bin/env python3
"""机械臂校准诊断脚本 - 读取舵机寄存器确认 homing_offset 是否已写入硬件"""

import sys
import os

# 添加路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from hal.ftservo_driver import FTServoBus
from hal.arm.driver import load_calibration, ArmConfig

# 校准数据
calib = load_calibration()
if calib is None:
    print("校准文件不存在！")
    sys.exit(1)

print("=" * 70)
print("校准文件内容:")
print("=" * 70)
for joint, data in calib.items():
    print(f"  {joint}: id={data['id']}, homing_offset={data['homing_offset']}, "
          f"range_min={data['range_min']}, range_max={data['range_max']}")

# 连接舵机
config = ArmConfig()
bus = FTServoBus(config.port, config.baudrate)

if not bus.connect():
    print("连接舵机失败！")
    sys.exit(1)

print("\n" + "=" * 70)
print("读取舵机寄存器:")
print("=" * 70)

joint_mapping = {
    "shoulder_pan": "base",
    "shoulder_lift": "shoulder",
    "elbow_flex": "elbow",
    "wrist_flex": "wrist_flex",
    "wrist_roll": "wrist_roll",
    "gripper": "gripper",
}

for aloha_joint, data in calib.items():
    servo_id = data['id']
    homing_offset = data['homing_offset']
    our_joint = joint_mapping.get(aloha_joint, aloha_joint)
    
    # 读取 Present_Position (地址56, 2字节)
    present_pos, comm_result, error = bus.packet_handler.read2ByteTxRx(servo_id, 56)
    
    # 读取 Homing_Offset (地址31, 2字节) - 这是关键！
    homing_reg, comm_result2, error2 = bus.packet_handler.read2ByteTxRx(servo_id, 31)
    
    # 读取 Min_Position_Limit (地址9, 2字节)
    min_limit, comm_result3, error3 = bus.packet_handler.read2ByteTxRx(servo_id, 9)
    
    # 读取 Max_Position_Limit (地址11, 2字节)
    max_limit, comm_result4, error4 = bus.packet_handler.read2ByteTxRx(servo_id, 11)
    
    # 读取 Operating_Mode (地址33, 1字节)
    mode, comm_result5, error5 = bus.packet_handler.read1ByteTxRx(servo_id, 33)
    
    comm_ok = all(r == 0 for r in [comm_result, comm_result2, comm_result3, comm_result4, comm_result5])
    
    if comm_ok:
        print(f"\n  [{aloha_joint}] ID={servo_id} ({our_joint}):")
        print(f"    Present_Position = {present_pos}")
        print(f"    Homing_Offset    = {homing_reg}  (校准文件: {homing_offset})")
        print(f"    Min_Position     = {min_limit}  (校准文件: {data['range_min']})")
        print(f"    Max_Position     = {max_limit}  (校准文件: {data['range_max']})")
        print(f"    Operating_Mode   = {mode}")
        
        # 判断 homing_offset 是否写入
        if homing_reg == homing_offset:
            print(f"    >>> Homing_Offset 已写入硬件 ✓")
        elif homing_reg == 0 and homing_offset != 0:
            print(f"    >>> Homing_Offset 未写入硬件！寄存器=0 但校准值={homing_offset} ✗")
        else:
            print(f"    >>> Homing_Offset 不匹配！寄存器={homing_reg} 校准值={homing_offset} ✗")
        
        # 计算验证
        # 如果 homing_offset 已写入: Present_Position = Actual_Position - Homing_Offset
        # 校准零位时 Present_Position 应为 2048
        # 所以 Actual_Position = 2048 + Homing_Offset
        actual_pos = present_pos + homing_reg  # 如果homing_offset已写入
        print(f"    推算 Actual_Position = Present({present_pos}) + Homing({homing_reg}) = {actual_pos}")
        
        # 计算当前角度
        scale = 4096 / 360
        angle = (present_pos - 2048) / scale
        print(f"    当前角度(假设已校准) = ({present_pos} - 2048) / {scale:.4f} = {angle:.1f}°")
    else:
        print(f"\n  [{aloha_joint}] ID={servo_id}: 通信失败")

print("\n" + "=" * 70)
print("诊断总结:")
print("=" * 70)
print("如果 Homing_Offset 未写入硬件，则 _get_angle_offset 应返回 2048+homing_offset")
print("如果 Homing_Offset 已写入硬件，则 _get_angle_offset 应返回 2048")

bus.disconnect()
