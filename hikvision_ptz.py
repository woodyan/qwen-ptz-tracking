"""Verified positioning for the channel 1 Hikvision ball camera."""
import os
CAMERA_HOST = os.environ.get("PTZ_CAMERA_HOST", "")
import time
from xml.etree import ElementTree as ET

import requests
from requests.auth import HTTPDigestAuth

BASE = f"http://{CAMERA_HOST}/ISAPI/PTZCtrl/channels/1/"
MOTION_LABELS = {"left": "向左", "right": "向右", "up": "向上", "down": "向下"}


class DeviceError(Exception):
    pass


class HikvisionPTZ:
    def __init__(self, credentials):
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.auth = HTTPDigestAuth(*credentials)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.session.close()

    def position(self):
        try:
            response = self.session.get(BASE + "status", timeout=3)
            response.raise_for_status()
            root = ET.fromstring(response.content)
            tags = ("azimuth", "elevation", "absoluteZoom")
            return tuple(int(root.findtext(".//{*}AbsoluteHigh/{*}" + tag)) for tag in tags)
        except (requests.RequestException, ET.ParseError, ValueError, TypeError) as exc:
            raise DeviceError("读取云台位置失败，请检查设备连接和账号权限。") from exc

    @staticmethod
    def target(current, action, degrees):
        pan, tilt, zoom = current
        delta = round(degrees * 10)
        if action == "left":
            pan = (pan + delta) % 3600
        elif action == "right":
            pan = (pan - delta) % 3600
        elif action == "up":
            tilt = max(0, tilt - delta)
        elif action == "down":
            tilt = min(900, tilt + delta)
        return pan, tilt, zoom

    def begin_absolute(self, target):
        pan, tilt, zoom = target
        xml = ('<PTZData version="2.0" xmlns="http://www.hikvision.com/ver20/XMLSchema">'
               f'<AbsoluteHigh><elevation>{tilt}</elevation><azimuth>{pan}</azimuth>'
               f'<absoluteZoom>{zoom}</absoluteZoom></AbsoluteHigh></PTZData>')
        try:
            response = self.session.put(BASE + "absolute", data=xml.encode("utf-8"),
                                        headers={"Content-Type": "application/xml"}, timeout=4)
            response.raise_for_status()
            if ET.fromstring(response.content).findtext(".//{*}statusCode") != "1":
                raise DeviceError("球机拒绝了绝对定位指令。")
        except (requests.RequestException, ET.ParseError) as exc:
            raise DeviceError("云台命令未获得设备确认，请用海康预览页检查当前位置。") from exc

    def momentary(self, pan, tilt, duration_ms):
        xml = ('<PTZData version="2.0" xmlns="http://www.hikvision.com/ver20/XMLSchema">'
               f'<pan>{pan}</pan><tilt>{tilt}</tilt><zoom>0</zoom>'
               f'<Momentary><duration>{duration_ms}</duration></Momentary></PTZData>')
        try:
            response = self.session.put(BASE + "momentary", data=xml.encode("utf-8"),
                                        headers={"Content-Type": "application/xml"}, timeout=1.5)
            response.raise_for_status()
            if ET.fromstring(response.content).findtext(".//{*}statusCode") != "1":
                raise DeviceError("球机拒绝了手部跟踪的定时运动指令。")
        except (requests.RequestException, ET.ParseError) as exc:
            raise DeviceError("手部跟踪的定时运动指令未收到设备确认。") from exc

    def go_to(self, target):
        pan, tilt, zoom = target
        self.begin_absolute(target)
        deadline = time.monotonic() + 15
        stable = 0
        while time.monotonic() < deadline:
            actual = self.position()
            horizontal = abs((actual[0] - pan + 1800) % 3600 - 1800)
            if horizontal <= 5 and abs(actual[1] - tilt) <= 3 and abs(actual[2] - zoom) <= 1:
                stable += 1
                if stable >= 3:
                    return actual
            else:
                stable = 0
            time.sleep(0.25)
        raise DeviceError("设备已接收命令，但未确认到位。请查看球机当前画面。")


def describe(position):
    pan, tilt, zoom = position
    return f"水平 {pan / 10:.1f}°，俯仰 {tilt / 10:.1f}°，变焦读数 {zoom}"

