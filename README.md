# 本地视觉模型与云台相机跟踪

通过本地 Qwen 视觉模型进行画面问答和云台控制。本例使用海康 ISAPI 云台摄像机，以手掌为测试目标，演示跟踪与自动变焦。实时手掌检测由 MediaPipe 在 CPU 上完成，Qwen 用于按需视觉问答和部分目标识别。其他物体和其他厂商摄像机需要额外适配。

## 模块

- cli.py 提供本地启动参数。
- server.py 和 index.html 提供本地控制台、命令分发和模型请求。
- hikvision_ptz.py 通过海康 ISAPI 控制云台。
- hikvision_tracking.py 读取 RTSP 视频并提供跟踪基础。
- hand_tracking.py 负责手掌检测、运动预测和变焦。

## 测试设备

原项目测试使用 NVIDIA GeForce RTX 5070 Ti（16 GB 显存），本地运行 Qwen3.6-35B-A3B 量化视觉模型。模型推理和实时手掌检测分别使用 GPU/CPU 资源，具体性能取决于模型、推理服务和硬件配置。

## 准备

在 Windows 安装 Python 3.10 和依赖，联网执行 `python -m pip install -r requirements.txt`。创建 hand_runtime 文件夹，将 [MediaPipe Hand Landmarker 模型](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) 保存为 hand_runtime/hand_landmarker.task。

用户自行下载并部署本地 Qwen 视觉模型和匹配的视觉投影文件，启动支持视觉的 llama.cpp 服务。服务默认地址 http://127.0.0.1:8106，需要支持 /health、/v1/chat/completions 和模型别名 local。项目不包含模型文件。

## 使用

执行 `python cli.py --camera-host CAMERA_IP --model-url http://127.0.0.1:8106 --open`，将 CAMERA_IP 换成实际地址。本地网页位于 127.0.0.1:8110。输入相机用户名和密码后连接，可选择画面或云台控制，再输入跟踪手部的指令。提前准备依赖和模型后可离线运行。

当前设备适配使用 ISAPI PTZ channel 1 和 RTSP /Streaming/Channels/102。不同设备的云台方向、限位、变焦范围需要适配并验证，现场保持可停止。

## 凭据

用户名与密码由用户在本地页面输入并保存在应用进程中，用于 HTTP Digest 和 RTSP。使用可信隔离网络。勿把密码、私人配置、日志、模型或视频提交到仓库。

## 当前状态

原版本已实测手部追踪及双向变焦。开源整理版本的 CLI 和模型、摄像机完整联调尚需验证。项目依赖由各自许可证约束。
