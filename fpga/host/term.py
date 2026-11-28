"""Minimal serial terminal for the PYNQ board's console (Python stdlib only).

Run on vlsi126 while the board is claimed:   python3 term.py /dev/ttyUSB2
Quit with Ctrl-]  (Ctrl + right square bracket). Only one program can use the port at a time.
"""
import os, select, sys, termios, tty
dev = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyUSB2"
fd = os.open(dev, os.O_RDWR | os.O_NOCTTY)
tty.setraw(fd)
a = termios.tcgetattr(fd)
a[2] |= termios.CLOCAL | termios.CREAD
a[4] = a[5] = termios.B115200
termios.tcsetattr(fd, termios.TCSANOW, a)
old = termios.tcgetattr(0)
tty.setraw(0)
print(f"connected to {dev} at 115200 - quit with Ctrl-]\r")
try:
    while True:
        r, _, _ = select.select([fd, 0], [], [])
        if fd in r:
            os.write(1, os.read(fd, 4096))
        if 0 in r:
            c = os.read(0, 1024)
            if b"\x1d" in c:
                break
            os.write(fd, c)
finally:
    termios.tcsetattr(0, termios.TCSADRAIN, old)
    print("\ndisconnected")
