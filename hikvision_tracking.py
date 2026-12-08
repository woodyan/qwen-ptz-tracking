"""Short, bounded tracking runs using local Qwen grounding and optical flow."""
import os
CAMERA_HOST = os.environ.get("PTZ_CAMERA_HOST", "")
import base64
from collections import deque
import json
from threading import Condition, Event, Thread
import time
from urllib.parse import quote

import av
import cv2
import numpy as np
import requests

from hikvision_ptz import DeviceError, HikvisionPTZ

MODEL = os.environ.get("QWEN_MODEL_URL", "http://127.0.0.1:8106").rstrip("/") + "/v1/chat/completions"
STREAM = f"@{CAMERA_HOST}:554/Streaming/Channels/102"
KEYS = ("left", "top", "right", "bottom")
BOX = {"type": "object", "properties": {
    key: {"type": "integer", "minimum": 0, "maximum": 1000} for key in KEYS},
    "required": KEYS, "additionalProperties": False}
SCHEMA = {"type": "object", "properties": {
    "white_tops": {"type": "array", "items": BOX, "maxItems": 6}},
    "required": ["white_tops"], "additionalProperties": False}


class LiveFrames:
    def __init__(self, credentials, sample_interval=.095):
        self.sample_interval = sample_interval
        username, password = (quote(value, safe="") for value in credentials)
        self.url = f"rtsp://{username}:{password}{STREAM}"
        self.frames = deque(maxlen=100)
        self.changed = Condition()
        self.stop = Event()
        self.failed = False
        self.worker = Thread(target=self.read, daemon=True)
        self.worker.start()

    def read(self):
        try:
            av.logging.set_level(av.logging.PANIC)
            with av.open(self.url, timeout=(5, 4), options={"rtsp_transport": "tcp",
                         "fflags": "nobuffer", "flags": "low_delay", "max_delay": "0"}) as source:
                last = 0
                for picture in source.decode(video=0):
                    if self.stop.is_set():
                        break
                    now = time.monotonic()
                    if now - last < self.sample_interval:
                        continue
                    frame = picture.to_ndarray(format="bgr24")
                    with self.changed:
                        self.frames.append((now, frame))
                        self.changed.notify_all()
                    last = now
        except Exception:
            # The RTSP URL in a decoder exception can contain credentials.
            pass
        finally:
            with self.changed:
                self.failed = True
                self.changed.notify_all()

    def latest(self):
        with self.changed:
            self.changed.wait_for(lambda: self.frames or self.failed, timeout=8)
            if self.frames and time.monotonic() - self.frames[-1][0] < 1:
                return self.frames[-1]
        raise DeviceError("海康实时流没有可用画面。")

    def after(self, stamp):
        with self.changed:
            self.changed.wait_for(lambda: self.failed or
                                  (self.frames and self.frames[-1][0] > stamp), timeout=0.35)
            return [pair for pair in self.frames if pair[0] > stamp]

    def close(self):
        self.stop.set()
        self.worker.join(timeout=5)


def select_white(frame):
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise DeviceError("视频帧编码失败。")
    uri = "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode()
    prompt = ("Find each real visible person wearing a predominantly white upper garment. "
              "Exclude walls, monitors and furniture. Return every match, or empty if none. "
              "For each match, give a tight bounding box around the white upper garment itself "
              "without the head or legs. Coordinates are normalized 0 to 1000. Return JSON only.")
    body = {"model": "local", "temperature": 0, "max_tokens": 150, "cache_prompt": False,
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                         {"type": "text", "text": prompt}]}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "white_shirt_target", "strict": True, "schema": SCHEMA}}}
    with requests.Session() as session:
        session.trust_env = False
        result = session.post(MODEL, json=body, timeout=20)
        result.raise_for_status()
    return json.loads(result.json()["choices"][0]["message"]["content"])["white_tops"]


def color_ratio(frame, box):
    x0, y0, x1, y1 = bounds(box, frame.shape)
    crop = frame[y0:y1, x0:x1]
    if not crop.size:
        return 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return float(np.mean((hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 128)))


def bounds(box, shape):
    h, w = shape[:2]
    a, b, c, d = map(int, box)
    return max(0, a), max(0, b), min(w, c), min(h, d)


def features(gray, box):
    a, b, c, d = bounds(box, gray.shape)
    mask = np.zeros(gray.shape, np.uint8)
    if a < c and b < d:
        mask[b:d, a:c] = 255
    return cv2.goodFeaturesToTrack(gray, 75, 0.012, 4, mask=mask, blockSize=5)


def flow(previous, gray, points, box):
    if points is None or len(points) < 7:
        return None
    options = dict(winSize=(21, 21), maxLevel=3)
    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, **options)
    if moved is None:
        return None
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, previous, moved, None, **options)
    if back is None:
        return None
    good = ((status.ravel() == 1) & (reverse.ravel() == 1) &
            (np.linalg.norm((points - back).reshape(-1, 2), axis=1) < 1.8))
    if np.count_nonzero(good) < 7:
        return None
    offset = (moved - points).reshape(-1, 2)[good]
    shift = np.median(offset, axis=0)
    consistent = np.linalg.norm(offset - shift, axis=1) < 7
    if np.count_nonzero(consistent) < 7 or np.linalg.norm(shift) > 65:
        return None
    return box + np.tile(np.median(offset[consistent], axis=0), 2), moved[good][consistent]


def nearby(previous, gray, frame, box, threshold):
    x0, y0, x1, y1 = bounds(box, gray.shape)
    patch = previous[y0:y1, x0:x1]
    if min(patch.shape) < 18 or np.std(patch) < 10:
        return None
    left, top, right, bottom = bounds((x0 - 80, y0 - 70, x1 + 80, y1 + 70), gray.shape)
    area = gray[top:bottom, left:right]
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED))
    candidate = np.array((left + x, top + y, left + x + patch.shape[1], top + y + patch.shape[0]), dtype=float)
    if score >= 0.76 and color_ratio(frame, candidate) >= threshold:
        pts = features(gray, candidate)
        if pts is not None and len(pts) >= 7:
            return candidate, pts
    return None



SESSION_SECONDS = 90
SEARCH_OFFSETS = (6, 12, 20)


def locate(frame, boxes):
    if len(boxes) != 1:
        return None
    values = [boxes[0][key] for key in KEYS]
    if any(type(value) is not int or not 0 <= value <= 1000 for value in values):
        return None
    h, w = frame.shape[:2]
    box = np.array(values, dtype=float) * (w, h, w, h) / 1000
    if min(box[2:] - box[:2]) >= 18 and color_ratio(frame, box) >= .09:
        return box
    return None


def shirt_profile(frame, box):
    x0, y0, x1, y1 = bounds(box, frame.shape)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [1, 2], None, [8, 12], [0, 256, 0, 256])
    return cv2.normalize(histogram, None, alpha=1, norm_type=cv2.NORM_L1)


def center(box, width, height):
    return ((box[:2] + box[2:]) / 2) / (width, height)


def recover(stream, device, cancel, report, exit_x, reference, deadline):
    direction = "right" if exit_x >= .64 else "left" if exit_x <= .36 else None
    start = device.position()
    position = start
    moves = 0
    offsets = (0, *SEARCH_OFFSETS) if direction else (0,)
    label = {"left": "左侧", "right": "右侧"}.get(direction, "当前画面")
    for offset in offsets:
        if cancel.is_set() or time.monotonic() >= deadline:
            break
        report("searching", f"目标暂时离开视野，正向{label}寻找（{offset}°）。")
        if offset:
            target = device.target(start, direction, offset)
            position = device.go_to(target)
            moves += 1
            if cancel.wait(.28):
                break
        if cancel.is_set() or time.monotonic() >= deadline:
            break
        stamp, frame = stream.latest()
        boxes = select_white(frame)
        if cancel.is_set() or time.monotonic() >= deadline:
            break
        if len(boxes) > 1:
            return None, position, moves, "找到多位白衣人，无法确定原目标，已停止。"
        box = locate(frame, boxes)
        if box is None:
            continue
        x, _ = center(box, frame.shape[1], frame.shape[0])
        if not offset and abs(x - exit_x) > .34:
            continue
        profile = shirt_profile(frame, box)
        if profile is not None and cv2.compareHist(reference, profile, cv2.HISTCMP_BHATTACHARYYA) <= .55:
            return (stamp, frame, box), position, moves, ""

    reason = "已做完有限范围搜索，未重新找到白衣目标。" if direction else "目标丢失，且没有可靠的出画方向，已停止。"
    return None, position, moves, reason

def track(credentials, cancel, report):
    stream = LiveFrames(credentials)
    total = moved = reacquired = searches = 0
    try:
        for _ in range(2):
            if cancel.is_set():
                return
            stamp, seed = stream.latest()
            started = time.monotonic()
            boxes = select_white(seed)
            elapsed = round(time.monotonic() - started, 2)
            if cancel.is_set():
                return
            if len(boxes) > 1:
                report("stopped", "画面里有多位白衣人，云台保持原位。", inference_s=elapsed)
                return
            box = locate(seed, boxes)
            if box is not None:
                break
        else:
            report("stopped", "千问没找到一个清楚、唯一的白衣目标。", inference_s=elapsed)
            return

        reference = shirt_profile(seed, box)
        h, w = seed.shape[:2]
        threshold = max(.08, color_ratio(seed, box) * .4)
        gray = cv2.cvtColor(seed, cv2.COLOR_BGR2GRAY)
        points = features(gray, box)
        report("tracking", "已选中白衣目标，正在跟随。", inference_s=elapsed, reacquired=0)
        deadline = time.monotonic() + SESSION_SECONDS
        last_order = last_report = 0.
        stale_color = 0
        x, y = center(box, w, h)
        reason = f"{SESSION_SECONDS} 秒测试窗口结束。"
        with HikvisionPTZ(credentials) as device:
            initial = position = device.position()
            while not cancel.is_set() and time.monotonic() < deadline:
                batch = stream.after(stamp)
                if not batch:
                    if time.monotonic() - stamp > 1:
                        reason = "实时视频中断，已停止。"
                        break
                    continue
                lost = False
                for seen, frame in batch:
                    if cancel.is_set():
                        break
                    next_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    updated = flow(gray, next_gray, points, box)
                    if updated is None:
                        updated = nearby(gray, next_gray, frame, box, threshold)
                    if updated is None:
                        lost = True
                        break
                    next_box, points = updated
                    stamp, gray = seen, next_gray
                    total += 1
                    if total % 6 == 0:
                        points = features(gray, next_box)
                        stale_color = stale_color + 1 if color_ratio(frame, next_box) < threshold else 0
                    if stale_color >= 2:
                        lost = True
                        break
                    box = next_box
                    x, y = center(box, w, h)
                    if not (.035 < x < .965 and .05 < y < .95):
                        lost = True
                        break
                if cancel.is_set():
                    break
                if lost:
                    if searches >= 3:
                        reason = "已达到本次重新找回次数上限，跟踪结束。"
                        break
                    searches += 1
                    found, position, search_moves, reason = recover(
                        stream, device, cancel, report, x, reference, deadline)
                    moved += search_moves
                    if found is None:
                        break
                    stamp, seed, box = found
                    gray = cv2.cvtColor(seed, cv2.COLOR_BGR2GRAY)
                    points = features(gray, box)
                    x, y = center(box, w, h)
                    stale_color = 0
                    reacquired += 1
                    last_order = time.monotonic()
                    report("tracking", "已重新锁定白衣目标，继续跟拍。", reacquired=reacquired,
                           frames=total, corrections=moved, position=position)
                    reason = f"{SESSION_SECONDS} 秒测试窗口结束。"
                    continue

                now = time.monotonic()
                if now - last_report >= .75:
                    report("tracking", "正在跟随白衣目标。", frames=total, corrections=moved,
                           center=[round(float(x), 3), round(float(y), 3)], position=position,
                           reacquired=reacquired)
                    last_report = now
                distance = abs(x - .5)
                interval = .65 if distance >= .24 else 1.
                if distance <= .065 or now - stamp > .45 or now - last_order < interval:
                    continue
                action = "right" if x > .5 else "left"
                current = device.position()
                if cancel.is_set():
                    break
                target = device.target(current, action, min(6., max(1.2, distance * 19)))
                position = device.go_to(target)
                moved += int(position != current)
                last_order = time.monotonic()
            reason = "已按停止指令结束跟踪。" if cancel.is_set() else reason
            report("stopped", reason, frames=total, corrections=moved, initial=initial,
                   position=position, reacquired=reacquired)
    finally:
        stream.close()

