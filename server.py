import os
CAMERA_HOST = os.environ.get("PTZ_CAMERA_HOST", "")
import base64
from io import BytesIO
import json
import re
from pathlib import Path
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Lock, Thread
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import webbrowser

from hikvision_ptz import DeviceError, HikvisionPTZ, MOTION_LABELS, describe

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "index.html"
ADDRESS = "127.0.0.1:8110"
URL = "http://" + ADDRESS
MODEL = os.environ.get("QWEN_MODEL_URL", "http://127.0.0.1:8106").rstrip("/")

CAMERA_STREAM = f"@{CAMERA_HOST}:554/Streaming/Channels/102"
PTZ_DIRECTIONS = {"左": "left", "右": "right", "上": "up", "下": "down"}
PTZ_MOVE = re.compile(
    r"(?:请|帮我|请帮我|把云台|让云台|云台)*(?:(?:向|往)?([左右上下])"
    r"(?:转动|旋转|移动|转|移)?|(?:转向|转到)([左右上下]))"
    r"(?:转动|旋转|移动|转|移)?([0-9０-９一二三四五六七八九十两]+(?:[.．][0-9０-９]+)?)"
    r"(?:度|°)"
)
TRACK_WHITE = re.compile(r"(?:请|帮我|请帮我|让云台|用云台|用摄像头|摄像头|云台)*(?:识别|找到)?"
                         r"(?:跟拍|跟踪|跟住|追踪|锁定|并)?(?:跟拍|跟踪|跟住|追踪|锁定)?"
                         r"(?:一个|那位|那个|一位)?穿白色?(?:的)?(?:上衣|衣服|衣裳|T恤|外套)的人"
                         r"(?:并(?:用摄像头)?跟踪|并跟拍|的移动|走动)?")
TRACK_STOP = {"停止跟踪", "停止跟拍", "停止追踪", "停止云台跟踪", "停止跟踪手", "停止手部跟踪", "停止跟踪我的手"}
HAND_START = re.compile(
    r"(?:请帮我|请|帮我|可否|可以|能否|能不能|用云台|让云台|控制云台|用摄像头|让摄像头|摄像头|云台)*"
    r"(?:跟踪|追踪|跟住|跟拍|跟着|锁定)(?:一下|我的|这只|一只|这个)*手(?:部|掌)?"
    r"(?:的位置|位置)?(?:移动)?"
    r"(?:[，,、]?(?:让|保持)(?:我的)?手(?:部|掌)?(?:一直)?在(?:屏幕|画面)(?:的)?(?:中心|中央|中间))?"
)
PTZ_HOME = {"回原位", "回到原位", "返回原位", "回到起点", "回起点", "回到刚才的位置", "回到初始位置", "回到原来的位置"}
PTZ_STATUS = {"查看云台位置", "读取云台位置", "当前云台位置", "云台现在的位置", "云台现在在哪", "云台位置"}


HAND_TRACK = re.compile(r"(?:跟踪|追踪|追随|跟着|跟住|跟上|跟拍)(?:一下|我的|你的|这只|一只|这个|跟着)*手|保持(?:我的|这只)?手在.{0,8}(?:中心|中央|中间)")


def ptz_form(prompt):
    command = re.sub(r"\s+", "", prompt).rstrip("。！!")
    direct = re.sub(r"^(?:请帮我|请|帮我)", "", command)
    if direct.rstrip("？?") in PTZ_STATUS:
        return "status", None
    if direct in PTZ_HOME:
        return "home", None
    matched = PTZ_MOVE.fullmatch(command)
    if matched:
        return PTZ_DIRECTIONS[matched[1] or matched[2]], matched
    return None, None


def ptz_intent(prompt):
    expected, matched = ptz_form(prompt)
    if expected is None:
        return None

    payload = {"model": "local", "temperature": 0, "max_tokens": 64, "stream": False,
               "messages": [{"role": "system", "content":
                "把用户的一条云台指令转为 JSON。action 为 left、right、up、down、home、status 或 unsupported。"
                "向左 left，向右 right，向上 up，向下 down，回原位 home。degrees 填明确指定的角度，home 和 status 填 0。"
                "严格遵照原意，不补角度，不执行多步指令。"},
                {"role": "user", "content": prompt}],
               "response_format": {"type": "json_schema", "json_schema": {"name": "ptz_command",
                "strict": True, "schema": {"type": "object", "properties": {
                "action": {"type": "string", "enum": [*MOTION_LABELS, "home", "status", "unsupported"]},
                "degrees": {"type": "number"}}, "required": ["action", "degrees"],
                "additionalProperties": False}}}}
    request = Request(MODEL + "/v1/chat/completions", json.dumps(payload).encode("utf-8"),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=12) as upstream:
        choice = json.load(upstream)["choices"][0]["message"]["content"]
    intent = json.loads(choice)
    if intent["action"] != expected:
        return None
    degrees = intent["degrees"]
    if expected in MOTION_LABELS:
        if type(degrees) not in (int, float) or not 1 <= degrees <= 90:
            return None
        literal = matched[3].replace("．", ".")
        if all(char.isdecimal() or char == "." for char in literal):
            requested = float(literal)
        else:
            digits = dict(zip("一二三四五六七八九两", (1, 2, 3, 4, 5, 6, 7, 8, 9, 2)))
            if "十" in literal and literal.count("十") == 1:
                tens, units = literal.split("十")
                requested = 10 * (digits.get(tens, -100) if tens else 1) + (digits.get(units, -100) if units else 0)
            else:
                requested = digits.get(literal, -100)
        if not 1 <= requested <= 90 or abs(requested - degrees) > 0.0001:
            return None
    return expected, degrees

def capture_frame(credentials):
    import av

    username, password = credentials
    userinfo = quote(username, safe="") + ":" + quote(password, safe="")
    av.logging.set_level(av.logging.PANIC)
    stream_url = "rtsp://" + userinfo + CAMERA_STREAM
    with av.open(stream_url, timeout=(5, 5),
                 options={"rtsp_transport": "tcp", "fflags": "nobuffer"}) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index >= 3:
                break
        else:
            raise RuntimeError("camera returned no usable video frame")
        image = frame.to_image()

    image.thumbnail((1024, 768))
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

def model_ready():
    try:
        with urlopen(MODEL + "/health", timeout=2) as response:
            return json.load(response).get("status") == "ok"
    except (URLError, OSError, ValueError):
        return False

class ChatServer(ThreadingHTTPServer):
    model_process = None
    camera_credentials = None
    ptz_origin = None
    ptz_lock = Lock()
    tracking_cancel = None
    tracking_status = {"phase": "idle", "message": ""}

    def tracking_report(self, phase, message, **details):
        self.tracking_status = {**self.tracking_status, **details, "phase": phase, "message": message}

    def start_tracking(self, target):
        if not self.ptz_lock.acquire(blocking=False):
            raise DeviceError("云台正在执行另一条指令。")
        credentials = self.camera_credentials
        if credentials is None:
            self.ptz_lock.release()
            raise DeviceError("请先连接海康摄像头。")
        cancel = Event()
        self.tracking_cancel = cancel
        label = "手掌" if target == "hand" else "白衣目标"
        self.tracking_status = {"phase": "selecting", "target": target,
                                "message": f"正在从实时画面寻找{label}。"}

        def run():
            try:
                if target == "hand":
                    from hand_tracking import track_hand
                    track_hand(credentials, cancel, self.tracking_report)
                else:
                    from hikvision_tracking import track
                    track(credentials, cancel, self.tracking_report)
            except DeviceError as exc:
                self.tracking_report("error", str(exc))
            except Exception as exc:
                print("Tracking error:", type(exc).__name__, file=sys.stderr, flush=True)
                self.tracking_report("error", "跟踪未完成，请检查模型、视频流和云台状态。")
            finally:
                if self.tracking_status["phase"] in ("selecting", "tracking", "searching", "stopping"):
                    self.tracking_report("stopped", "已停止跟踪。")
                self.tracking_cancel = None
                self.ptz_lock.release()

        Thread(target=run, daemon=True).start()

    def stop_tracking(self):
        cancel = self.tracking_cancel
        if cancel is not None:
            cancel.set()
        return cancel is not None
    checking_startup = True

    def start_model(self):
        # Start the OpenAI-compatible local model server separately.
        self.checking_startup = False


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, mime, body):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, body):
        self.respond(status, "application/json; charset=utf-8",
                     json.dumps(body, ensure_ascii=False).encode("utf-8"))

    def allowed(self):
        return (self.headers.get("Host") == ADDRESS
                and self.headers.get("Origin") in (None, URL))

    def do_GET(self):
        if not self.allowed():
            self.send_error(403)
        elif self.path == "/":
            self.respond(200, "text/html; charset=utf-8", PAGE.read_bytes())
        elif self.path == "/api/status":
            proc = self.server.model_process
            state = "ready" if model_ready() else (
                "starting" if self.server.checking_startup or
                (proc is not None and proc.poll() is None) else "offline")
            self.send_json(200, {"state": state, "camera_connected": self.server.camera_credentials is not None,
                                 "tracking": self.server.tracking_status})
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.allowed():
            self.send_error(403)
            return
        if self.path not in ("/api/chat", "/api/camera/connect", "/api/camera/disconnect", "/api/camera/stop-tracking"):
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 24_000:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError
        except (UnicodeDecodeError, ValueError):
            self.send_json(400, {"error": "无效的请求。"})
            return

        if self.path == "/api/camera/connect":
            self.connect_camera(body)
        elif self.path == "/api/camera/stop-tracking":
            self.stop_tracking()
        elif self.path == "/api/camera/disconnect":
            self.server.stop_tracking()
            with self.server.ptz_lock:
                self.server.camera_credentials = None
                self.server.ptz_origin = None
            self.send_json(200, {"camera_connected": False})
        else:
            self.chat(body)

    def connect_camera(self, body):
        username = body.get("username")
        password = body.get("password")
        if not (isinstance(username, str) and 0 < len(username.strip()) <= 128
                and isinstance(password, str) and 0 < len(password) <= 512):
            self.send_json(400, {"error": "请输入有效的设备账号和密码。"})
            return
        credentials = (username.strip(), password)
        try:
            capture_frame(credentials)
        except ImportError as exc:
            print(f"Camera dependency error: {exc}", file=sys.stderr, flush=True)
            self.send_json(503, {"error": "缺少视频组件，请用 Start-Qwen-Chat.cmd 启动。"})
            return
        except Exception:
            self.send_json(502, {"error": "无法读取海康实时流，请检查账号、密码和设备连接。"})
            return
        with self.server.ptz_lock:
            self.server.camera_credentials = credentials
            self.server.ptz_origin = None
        self.send_json(200, {"camera_connected": True})

    def chat(self, body):
        prompt = body.get("prompt", "")
        if not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 2000:
            self.send_json(400, {"error": "请输入 1 到 2000 个字符。"})
            return

        started = time.monotonic()
        command = re.sub(r"\s+", "", prompt).rstrip("。！!")
        if body.get("control_ptz") is True:
            if command in TRACK_STOP:
                self.stop_tracking()
                return
            target = None
            if HAND_START.fullmatch(command):
                target = "hand"
            elif TRACK_WHITE.fullmatch(command) and any(word in command for word in ("跟踪", "跟住", "跟拍", "追踪", "锁定")):
                target = "white"
            if target is not None:
                try:
                    self.server.start_tracking(target)
                except DeviceError as exc:
                    self.send_json(409, {"error": str(exc)})
                    return
                reply = ("已启动手部跟踪，请在画面里举起一只手掌。上方会显示跟踪状态，可随时停止。"
                         if target == "hand" else "本地千问正在选择白衣目标。跟拍状态会显示在上方，可随时停止。")
                self.send_json(200, {"reply": reply, "elapsed": round(time.monotonic() - started, 2)})
                return
            action, _ = ptz_form(prompt)
            if action is not None:
                self.control_ptz(prompt.strip(), started)
                return
        use_camera = body.get("use_camera") is True
        hand_tracking = HAND_TRACK.search(command) is not None
        content = prompt.strip()
        system = "用简洁中文回复。当前请求只有文字输入。"
        if use_camera:
            credentials = self.server.camera_credentials
            if credentials is None:
                self.send_json(409, {"error": "请先连接海康摄像头。"})
                return
            try:
                frame = capture_frame(credentials)
            except Exception:
                self.send_json(502, {"error": "未能从海康取得实时画面，请检查设备连接后重试。"})
                return
            content = [{"type": "image_url", "image_url": {"url": frame}},
                       {"type": "text", "text": content}]
            system = "用简洁中文回答。根据本次海康实时帧描述可见内容；看不清就直说。"

        system += (" 当前走问答通道，本次没有下发运动指令。平台的云台控制支持明确的转向角度、回原位、"
                   "位置查询、白衣人跟拍和手部跟踪。明确的跟踪指令需要在勾选控制云台时发送。"
                   "请区分当前请求是否执行和平台整体支持的功能。")
        if hand_tracking:
            system += " 用户问的是手部跟踪。如画面可用，先根据画面说明手是否可见，不要推测设备已经开始跟踪。"

        payload = {"model": "local", "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": content}],
            "max_tokens": 256, "temperature": 0.3, "stream": False}
        request = Request(MODEL + "/v1/chat/completions", json.dumps(payload).encode("utf-8"),
                          {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=90) as upstream:
                result = json.load(upstream)
            answer = result["choices"][0]["message"].get("content")
            if not answer:
                raise ValueError
        except HTTPError as exc:
            error = "模型正在启动，请稍后再试。" if exc.code == 503 else "本地模型未能处理这条指令。"
            self.send_json(502, {"error": error})
            return
        except (URLError, OSError, ValueError, KeyError, IndexError, TypeError):
            self.send_json(502, {"error": "暂时收不到本地模型的回复，请确认模型状态后重试。"})
            return

        timings = result.get("timings") or {}
        self.send_json(200, {"reply": answer, "elapsed": round(time.monotonic() - started, 2),
                             "tokens": (result.get("usage") or {}).get("completion_tokens"),
                             "tokens_per_second": timings.get("predicted_per_second"),
                             "used_camera": use_camera})

    def stop_tracking(self):
        active = self.server.stop_tracking()
        self.send_json(200, {"reply": "正在停止跟踪。" if active else "当前没有跟踪任务。",
                             "elapsed": 0.0})

    def control_ptz(self, prompt, started):
        credentials = self.server.camera_credentials
        if credentials is None:
            self.send_json(409, {"error": "请先连接海康摄像头。"})
            return
        try:
            intent = ptz_intent(prompt)
        except (URLError, OSError, ValueError, KeyError, IndexError, TypeError):
            self.send_json(502, {"error": "千问暂时无法解析云台指令。"})
            return
        if intent is None:
            self.send_json(400, {"error": "请一次输入一条指令，例如「向右转10度」「回原位」或「查看云台位置」。转动角度须在 1–90 度。"})
            return

        action, degrees = intent
        if not self.server.ptz_lock.acquire(blocking=False):
            self.send_json(409, {"error": "云台正在执行另一条指令。"})
            return
        try:
            if self.server.camera_credentials is not credentials:
                self.send_json(409, {"error": "摄像头连接已改变，请重新发送指令。"})
                return
            with HikvisionPTZ(credentials) as device:
                current = device.position()
                if action == "status":
                    reply = "球机位置：" + describe(current)
                else:
                    if action == "home":
                        target = self.server.ptz_origin
                        if target is None:
                            self.send_json(409, {"error": "本次连接还未记录原位。首次转动前会自动记录。"})
                            return
                        label = "已回到原位"
                    else:
                        target = device.target(current, action, degrees)
                        if self.server.ptz_origin is None:
                            self.server.ptz_origin = current
                        label = MOTION_LABELS[action] + "定位完成"
                    if current == target:
                        reply = "球机已在目标位置：" + describe(current)
                    else:
                        actual = device.go_to(target)
                        reply = f"{label}。{describe(current)} → {describe(actual)}。"
        except DeviceError as exc:
            self.send_json(502, {"error": str(exc)})
            return
        finally:
            self.server.ptz_lock.release()

        self.send_json(200, {"reply": reply, "elapsed": round(time.monotonic() - started, 2), "used_ptz": True})


def main():
    try:
        server = ChatServer(("127.0.0.1", 8110), Handler)
    except OSError:
        if "--open" in sys.argv:
            try:
                with urlopen(URL + "/api/status", timeout=3) as response:
                    if json.load(response).get("state") in {"ready","starting","offline"}:
                        webbrowser.open(URL)
                        return
            except (OSError, ValueError, AttributeError):
                pass
        raise
    with server:
        Thread(target=server.start_model, daemon=True).start()
        print(URL, flush=True)
        if "--open" in sys.argv:
            Thread(target=webbrowser.open, args=(URL,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.stop_tracking()

if __name__ == "__main__":
    main()
