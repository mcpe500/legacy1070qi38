#!/usr/bin/env python3
"""Capture raw frames on one interface into a file. Runs inside a network namespace, where the
process has CAP_NET_RAW.

Usage: sniff.py IFACE OUTFILE SECONDS [TCP_PORT]

The optional port keeps only the TCP frames of that port (IPv4). Without it every frame is kept.
"""
import socket
import sys
import time


def ports_of(frame):
    """(src_port, dst_port) of an IPv4 TCP frame, or None when the frame is something else."""
    if len(frame) < 34:
        return None
    if frame[12:14] != b"\x08\x00":        # not IPv4
        return None
    ihl = (frame[14] & 0x0F) * 4
    if frame[14 + 9] != 6:                 # not TCP
        return None
    off = 14 + ihl
    if len(frame) < off + 4:
        return None
    return int.from_bytes(frame[off:off + 2], "big"), int.from_bytes(frame[off + 2:off + 4], "big")


iface, out, seconds = sys.argv[1], sys.argv[2], float(sys.argv[3])
want_port = int(sys.argv[4]) if len(sys.argv) > 4 else None

s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(3))
s.bind((iface, 0))
s.settimeout(0.5)
buf = bytearray()
kept = 0
end = time.time() + seconds
while time.time() < end:
    try:
        data = s.recv(65535)
    except socket.timeout:
        continue
    except OSError:
        break
    if want_port is not None:
        p = ports_of(data)
        if p is None or want_port not in p:
            continue
    buf += data
    kept += 1
with open(out, "wb") as f:
    f.write(bytes(buf))
print("captured %d frames (%d bytes) -> %s" % (kept, len(buf), out))
