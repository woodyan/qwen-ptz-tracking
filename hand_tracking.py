"""Low-latency local palm tracking using short, device-timed PTZ moves."""
from collections import deque
from math import dist
from pathlib import Path
from statistics import median
import sys
import time

import cv2

from hikvision_ptz import DeviceError, HikvisionPTZ
from hikvision_tracking import LiveFrames

RUNTIME = Path(__file__).resolve().parent / "hand_runtime"
PALM = (0, 5, 9, 13, 17)
RUN_SECONDS = 90
ACQUIRE_SECONDS = 16
SEARCH_SECONDS = 4
LOST_SECONDS = 8
PULSE_MS = 200
LEAD_SECONDS = .21
PAN_MAX = 95
TILT_MAX = 88
ZOOM_MIN = 10
ZOOM_MAX = 32


def detector_options():
    if not (RUNTIME / "hand_landmarker.task").is_file():
        raise DeviceError("本机缺少手部检测模型。")
    if str(RUNTIME) not in sys.path:
        sys.path.append(str(RUNTIME))
    import mediapipe as mp

    return mp, mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(RUNTIME / "hand_landmarker.task")),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=.48, min_hand_presence_confidence=.48,
        min_tracking_confidence=.45,
    )


def clamp(value, low, high):
    return max(low, min(high, value))


def palm_center(hand):
    return (sum(hand[i].x for i in PALM) / len(PALM),
            sum(hand[i].y for i in PALM) / len(PALM))


def select_hand(hands, motion, stamp):
    if len(hands) == 1:
        return hands[0]
    if not hands or motion.point is None or not 0 < stamp - motion.stamp <= .35:
        return None
    elapsed = stamp - motion.stamp
    predicted = tuple(point + clamp(rate * elapsed, -.17, .17)
                      for point, rate in zip(motion.point, motion.velocity))
    distances = sorted((dist(palm_center(hand), predicted), index) for index, hand in enumerate(hands))
    nearest, index = distances[0]
    if nearest < .17 and distances[1][0] - nearest >= .085:
        return hands[index]
    return None


class PalmMotion:
    def __init__(self):
        self.point = None
        self.previous_sample = None
        self.velocity = (0., 0.)
        self.stamp = 0.

    def observe(self, hand, stamp):
        point = palm_center(hand)
        gap = stamp - self.stamp
        if self.point is None or not 0 < gap < .25:
            self.point, self.velocity = point, (0., 0.)
        else:
            frame_velocity = ((new - previous) / gap
                              for new, previous in zip(point, self.previous_sample))
            self.velocity = tuple(.36 * old + .64 * clamp(raw, -2.4, 2.4)
                                  for old, raw in zip(self.velocity, frame_velocity))
            self.point = tuple(.16 * previous + .84 * new for previous, new in zip(self.point, point))
        self.previous_sample = point
        self.stamp = stamp

    def speed(self):
        x, y = self.point
        vx, vy = self.velocity
        return (axis_speed(x - .5, vx, .044, PAN_MAX),
                axis_speed(.5 - y, -vy, .052, TILT_MAX))

    def exit_speed(self):
        def direction(point, speed):
            if point >= .86 or (point >= .70 and speed >= .24):
                return 1
            if point <= .14 or (point <= .30 and speed <= -.24):
                return -1
            return 0

        x, y = (direction(point, speed) for point, speed in zip(self.point, self.velocity))
        return 80 * x, -72 * y


def axis_speed(error, velocity, deadband, maximum):
    lead = clamp(velocity * LEAD_SECONDS, -.24, .24) if abs(velocity) >= .08 else 0.
    forecast_error = error + lead
    # Brake when the target is about to cross the center instead of reversing immediately.
    if abs(forecast_error) <= deadband or (abs(error) > deadband and error * forecast_error < 0):
        return 0
    magnitude = round(clamp(12 + (abs(forecast_error) - deadband) * 206, 12, maximum))
    return magnitude if forecast_error > 0 else -magnitude


def taper(rate, remaining):
    if not rate or remaining <= 8:
        return 0
    magnitude = min(abs(rate), max(8, int((remaining - 8) * .85)))
    return magnitude if rate > 0 else -magnitude


def limited_speed(speed, position, search_origin=None):
    pan, tilt = speed
    tilt_low, tilt_high = 0, 900
    if search_origin is not None:
        # A blind search has a local range even on a continuously rotating pan axis.
        yaw = (position[0] - search_origin[0] + 1800) % 3600 - 1800
        pan = taper(pan, 280 + yaw if pan > 0 else 280 - yaw)
        tilt_low = max(0, search_origin[1] - 230)
        tilt_high = min(900, search_origin[1] + 230)
    distance_tilt = tilt_high - position[1] if tilt > 0 else position[1] - tilt_low
    return pan, taper(tilt, distance_tilt)


def hold_tilt_at_limit(speed, position, palm_y):
    pan, tilt = speed
    elevation = position[1]
    # At an end stop, wait for an observed hand position back inward.
    if (elevation >= 880 and (tilt > 0 or palm_y < .575)
            or elevation <= 20 and (tilt < 0 or palm_y > .425)):
        tilt = 0
    return pan, tilt


def palm_extent(hand, width, height):
    size = min(width, height)
    return max(dist((hand[a].x * width, hand[a].y * height),
                    (hand[b].x * width, hand[b].y * height)) for a, b in ((0, 9), (5, 17))) / size


class AutoZoom:
    def __init__(self):
        self.sizes = deque(maxlen=7)
        self.centered_since = None
        self.next_at = 0.

    def target(self, position, now, *, point, velocity, extent, lost, at_limit):
        zoom = position[2]
        if point is None:
            self.centered_since = None
            if lost:
                self.sizes.clear()
            return max(ZOOM_MIN, zoom - 4) if lost and zoom > ZOOM_MIN and now >= self.next_at else None

        self.sizes.append(extent)
        size = median(self.sizes)
        x, y = point
        distance = max(abs(x - .5), abs(y - .5))
        speed = max(map(abs, velocity))
        steady = distance < .115 and speed < .27
        if steady:
            if self.centered_since is None:
                self.centered_since = now
        else:
            self.centered_since = None
        if now < self.next_at:
            return None
        if zoom > ZOOM_MIN and (distance > .26 or size > .22 or at_limit):
            return max(ZOOM_MIN, zoom - 4)
        if (zoom < ZOOM_MAX and size < .125 and len(self.sizes) >= 5
                and self.centered_since is not None and now - self.centered_since >= .65):
            return min(ZOOM_MAX, zoom + 3)
        return None

    def issued(self, now, zoomed_in):
        self.next_at = now + (1.1 if zoomed_in else .8)
        self.centered_since = None
        self.sizes.clear()


def timing(values):
    return round(median(values) * 1000, 1) if values else None


def track_hand(credentials, cancel, report):
    mp, options = detector_options()
    vision = mp.tasks.vision.HandLandmarker
    stream = LiveFrames(credentials, sample_interval=.035)
    samples = deque(maxlen=180)
    device_rtt = deque(maxlen=100)
    frame_to_acked = deque(maxlen=100)
    stats = dict(frames=0, corrections=0, search_moves=0, reacquired=0, confirmed_motion=False,
                 peak_pan_speed=0, peak_tilt_speed=0, zoom_moves=0)
    try:
        with vision.create_from_options(options) as detector, HikvisionPTZ(credentials) as device:
            initial = position = device.position()
            started = time.monotonic()
            deadline = started + RUN_SECONDS
            last_order = last_report = last_position = stamp = 0.
            motion = PalmMotion()
            zoom = AutoZoom()
            zoom_hold_until = 0.
            search_origin, search_speed = None, (0, 0)
            interrupted = ambiguous = False
            consecutive = 0
            moving = False
            reason = f"{RUN_SECONDS} 秒手部跟踪测试结束。"
            try:
                while not cancel.is_set() and time.monotonic() < deadline:
                    batch = stream.after(stamp)
                    if not batch:
                        if stream.failed or (stamp and time.monotonic() - stamp > 1.3):
                            reason = "海康视频中断，已停止手部跟踪。"
                            break
                        if not stamp and time.monotonic() - started > 9:
                            reason = "海康实时流没有送来画面。"
                            break
                        continue

                    stamp, frame = batch[-1]
                    began = time.monotonic()
                    if began - stamp > .3:
                        continue
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                                       int(stamp * 1000))
                    samples.append(time.monotonic() - began)
                    stats["frames"] += 1
                    now = time.monotonic()
                    hands = result.hand_landmarks
                    blind = False
                    speed = (0, 0)
                    point = None
                    extent = 0.
                    phase, message = "selecting", "请伸出一只手掌。"
                    hand = select_hand(hands, motion, stamp)
                    if hand is not None:
                        was_missing = motion.point is not None and now - motion.stamp > .20
                        consecutive = 1 if was_missing else consecutive + 1
                        motion.observe(hand, stamp)
                        if consecutive >= 2:
                            if interrupted:
                                stats["reacquired"] += 1
                            interrupted = ambiguous = False
                            search_origin, search_speed = None, (0, 0)
                            point = motion.point
                            extent = palm_extent(hand, frame.shape[1], frame.shape[0])
                            speed = motion.speed()
                            phase, message = "tracking", "正在预测手掌位置并跟随。"
                    elif motion.point is not None:
                        consecutive = 0
                        interrupted = True
                        lost = now - motion.stamp
                        phase, message = "searching", "暂时失去手掌，正在等待重新出现。"
                        if len(hands) > 1:
                            ambiguous = True
                            search_origin, search_speed = None, (0, 0)
                            message = "检测到多只手，已暂停转动。"
                        elif not ambiguous and .13 <= lost <= SEARCH_SECONDS:
                            if search_origin is None:
                                search_origin = device.position()
                                search_speed = motion.exit_speed()
                            if any(search_speed):
                                speed = search_speed
                                blind = True
                                message = "手掌已出画，正沿离开方向转动寻找。"
                        if lost > LOST_SECONDS:
                            reason = "未能找回手掌，已结束跟踪。"
                            break
                    elif now - started > ACQUIRE_SECONDS:
                        reason = "没有检测到一只清楚可见的手，已结束测试。"
                        break

                    if cancel.is_set():
                        break
                    if now - last_position >= .19:
                        position = device.position()
                        stats["confirmed_motion"] |= position != initial
                        last_position = time.monotonic()

                    raw_speed = speed
                    if point is not None:
                        speed = hold_tilt_at_limit(speed, position, point[1])
                    speed = limited_speed(speed, position, search_origin if blind else None)
                    at_limit = bool(raw_speed[1] and not speed[1] and (position[1] <= 20 or position[1] >= 880))
                    should_widen = (len(hands) == 0 and motion.point is not None and not ambiguous
                                    and now - motion.stamp > .22)
                    lens_target = zoom.target(position, now, point=point, velocity=motion.velocity,
                                              extent=extent, lost=should_widen, at_limit=at_limit)
                    if lens_target is not None and not cancel.is_set():
                        if moving:
                            device.momentary(0, 0, 80)
                            moving = False
                        device.begin_absolute((*position[:2], lens_target))
                        zoom.issued(time.monotonic(), lens_target > position[2])
                        zoom_hold_until = time.monotonic() + .30
                        stats["zoom_moves"] += 1
                        motion.velocity = (0., 0.)
                        message = "正在放大手掌画面。" if lens_target > position[2] else "正在拉远，给手掌留出空间。"

                    interval = .12 if max(map(abs, speed)) >= 45 else .15
                    if at_limit and lens_target is None and point is not None:
                        message = "已到俯仰边界，将继续水平跟随。"
                    if any(speed) and now >= zoom_hold_until and now - last_order >= interval and now - stamp <= .22:
                        if not cancel.is_set():
                            sent = time.monotonic()
                            moving = True
                            device.momentary(*speed, PULSE_MS)
                            last_order = time.monotonic()
                            device_rtt.append(last_order - sent)
                            frame_to_acked.append(last_order - stamp)
                            stats["corrections"] += 1
                            stats["search_moves"] += int(blind)
                            stats["peak_pan_speed"] = max(stats["peak_pan_speed"], abs(speed[0]))
                            stats["peak_tilt_speed"] = max(stats["peak_tilt_speed"], abs(speed[1]))
                    if not any(speed) and moving:
                        device.momentary(0, 0, 80)
                        moving = False

                    if now - last_report >= .55:
                        report(phase, message, **stats, position=position, zoom=position[2],
                                      detection_ms=timing(samples), command_ms=timing(device_rtt),
                                      frame_to_ack_ms=timing(frame_to_acked),
                                      center=[round(v, 3) for v in motion.point] if motion.point else None)
                        last_report = now
            finally:
                if moving:
                    device.momentary(0, 0, 80)

            position = device.position()
            stats["confirmed_motion"] |= position != initial
            if cancel.is_set():
                reason = "已按停止指令结束手部跟踪。"
            report("stopped", reason, **stats, initial=initial, position=position, zoom=position[2],
                          detection_ms=timing(samples), command_ms=timing(device_rtt),
                          frame_to_ack_ms=timing(frame_to_acked))
    finally:
        stream.close()

