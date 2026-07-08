#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HomeBot 硬件服务启动器
在一个终端中同时启动底盘、机械臂、视觉服务
支持 Ctrl+C 一键停止所有服务
"""

import os
import sys
import subprocess
import platform
import glob
import signal
import time
from pathlib import Path


def print_header():
    """打印启动标题"""
    print("=" * 60)
    print("       HomeBot 硬件服务启动器")
    print("=" * 60)
    print()
    print("服务列表:")
    print("  - 底盘服务 (麦克纳姆轮): tcp://*:5556")
    print("  - 机械臂服务 (SO101左臂): tcp://*:5557")
    print("  - 视觉服务 (摄像头发布): tcp://*:5560")
    print()
    print("串口配置从 configs/config.py 读取")
    print("可通过 --port 参数临时覆盖")
    print()


def list_serial_ports():
    """列出可用串口（跨平台）"""
    print("[信息] 可用串口:")
    
    system = platform.system()
    ports = []
    
    if system == "Windows":
        try:
            result = subprocess.run(
                ["mode"],
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='ignore',
                shell=True
            )
            for line in result.stdout.split('\n'):
                if 'COM' in line:
                    print(f"   {line.strip()}")
                    ports.append(line.strip())
        except Exception:
            pass
    else:
        patterns = []
        if system == "Darwin":
            patterns = ['/dev/tty.usbserial*', '/dev/tty.usbmodem*', '/dev/tty.SLAB*', '/dev/tty.wch*']
        else:
            patterns = ['/dev/ttyUSB*', '/dev/ttyACM*']
        
        for pattern in patterns:
            matched = glob.glob(pattern)
            for port in matched:
                print(f"   {port}")
                ports.append(port)
    
    if not ports:
        print("   未检测到串口")
    print()


def main():
    """主函数"""
    print_header()
    list_serial_ports()

    # 解析简单参数
    extra_args = sys.argv[1:]
    no_vision = "--no-vision" in extra_args
    no_arm = "--no-arm" in extra_args
    filtered_args = [a for a in extra_args if a not in ("--no-vision", "--no-arm")]

    src_dir = Path(__file__).parent / "src"
    if not src_dir.exists():
        print(f"[错误] 目录不存在: {src_dir}")
        sys.exit(1)

    processes = []

    def shutdown(signum=None, frame=None):
        """停止所有子进程"""
        print("\n[系统] 正在停止所有服务...")
        for name, proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for name, proc in processes:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
        print("[系统] 所有服务已停止")
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # 1. 启动运动服务（底盘+机械臂，共享串口总线）
    motion_service = "chassis"
    if not no_arm:
        motion_service = "both"

    motion_cmd = [
        sys.executable, "-m", "services.motion_service",
        "--service", motion_service,
    ] + filtered_args

    print(f"[启动] 运动服务 (底盘{'+机械臂' if not no_arm else ''})...")
    motion_proc = subprocess.Popen(motion_cmd, cwd=str(src_dir))
    processes.append(("运动服务", motion_proc))
    time.sleep(1)  # 等待串口初始化

    # 2. 启动视觉服务
    if not no_vision:
        vision_cmd = [sys.executable, "-m", "services.vision_service"]
        print("[启动] 视觉服务...")
        vision_proc = subprocess.Popen(vision_cmd, cwd=str(src_dir))
        processes.append(("视觉服务", vision_proc))

    print()
    print("=" * 60)
    print("所有服务已启动！按 Ctrl+C 停止")
    print("=" * 60)

    # 等待任意子进程退出
    try:
        while True:
            for name, proc in processes:
                ret = proc.poll()
                if ret is not None:
                    print(f"[警告] {name} 已退出 (code={ret})")
            time.sleep(0.5)
    except KeyboardInterrupt:
        shutdown()


if __name__ == "__main__":
    main()
