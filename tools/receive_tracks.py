#!/usr/bin/env python3
"""Minimal receiver for Fruit-Finder's UDP track stream (standard library only).

    fruitfinder --source=... --detector=classical --track --udp=127.0.0.1:9870
    python tools/receive_tracks.py --port 9870

Handles both --udp_format=binary (default) and --udp_format=json. The binary layout is
documented in include/fruitfinder/output/track_output.hpp. Copy this into your own
program as a starting point.
"""

import argparse
import json
import socket
import struct

CLASSES = ["banana", "apple", "orange", "lemon", "grape", "blueberry", "strawberry",
           "pineapple", "watermelon", "pear", "unknown"]
STATES = ["tentative", "confirmed", "lost"]

# magic, version, part, parts, count, seq, width, height, frame_id, t_ns
HEADER = struct.Struct("<4sBBBBIHHQq")
# id, class, state, reserved, x, y, w, h, vx, vy, confidence
RECORD = struct.Struct("<IBBH7f")
assert HEADER.size == 32 and RECORD.size == 36


def decode_binary(data):
    """Return a dict like the JSON format, or None if this is not a track packet."""
    if len(data) < HEADER.size:
        return None
    magic, version, part, parts, count, seq, width, height, frame_id, t_ns = \
        HEADER.unpack_from(data)
    if magic != b"FFTK" or version != 1 or len(data) != HEADER.size + count * RECORD.size:
        return None
    tracks = []
    for i in range(count):
        tid, cls, state, _, x, y, w, h, vx, vy, conf = \
            RECORD.unpack_from(data, HEADER.size + i * RECORD.size)
        tracks.append({"id": tid, "class": CLASSES[min(cls, 10)],
                       "state": STATES[min(state, 2)], "x": x, "y": y, "w": w, "h": h,
                       "vx": vx, "vy": vy, "confidence": conf})
    return {"frame": frame_id, "t_ns": t_ns, "width": width, "height": height,
            "part": part, "parts": parts, "seq": seq, "tracks": tracks}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=9870)
    ap.add_argument("--host", default="0.0.0.0", help="local address to bind")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = never)")
    args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    print(f"listening on UDP {args.host}:{args.port}")
    frames = 0
    while args.frames <= 0 or frames < args.frames:
        data, _ = sock.recvfrom(65536)
        msg = json.loads(data) if data[:1] == b"{" else decode_binary(data)
        if msg is None:
            continue
        if msg.get("part", 0) + 1 == msg.get("parts", 1):
            frames += 1
        print(f"frame {msg['frame']}  t={msg['t_ns'] / 1e9:.4f} s  {len(msg['tracks'])} track(s)")
        for t in msg["tracks"]:
            cx, cy = t["x"] + t["w"] / 2, t["y"] + t["h"] / 2
            print(f"  #{t['id']:<4} {t['class']:<10} centre ({cx:7.1f}, {cy:7.1f})  "
                  f"v ({t['vx']:7.1f}, {t['vy']:7.1f}) px/s  conf {t['confidence']:.2f}")


if __name__ == "__main__":
    main()
