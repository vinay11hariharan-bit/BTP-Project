"""Send files to the PYNQ board through its serial console (Python stdlib only).

Run on vlsi126 while the board is claimed and its console shows a shell prompt:
    python3 send_serial.py /dev/ttyUSB2 /home/xilinx/semg_btp emg_fpga.bit emg_fpga.hwh run_trial.py trial_s6_t1.npz
The files are packed into one .tar.gz, sent as base64 text, unpacked on the board into the
target folder and checked with md5sum. Nothing else on the board is touched.
"""
import base64, hashlib, io, os, select, sys, tarfile, termios, time, tty

def open_port(dev):
    fd = os.open(dev, os.O_RDWR | os.O_NOCTTY)
    tty.setraw(fd)
    a = termios.tcgetattr(fd)
    a[2] |= termios.CLOCAL | termios.CREAD
    a[4] = a[5] = termios.B115200
    termios.tcsetattr(fd, termios.TCSANOW, a)
    return fd

def drain(fd, secs, show=True):
    out, end = b"", time.time() + secs
    while time.time() < end:
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            d = os.read(fd, 65536); out += d
            if show: sys.stdout.write(d.decode(errors="replace")); sys.stdout.flush()
    return out

def send(fd, text):
    data = text.encode()
    for i in range(0, len(data), 256):          # small pieces; read back whatever the board says
        os.write(fd, data[i:i + 256])
        drain(fd, 0.0, show=False)

def main():
    dev, target, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as t:
        for f in files:
            t.add(f, arcname=os.path.basename(f))
    blob = buf.getvalue()
    md5 = hashlib.md5(blob).hexdigest()
    b64 = base64.encodebytes(blob).decode()       # 76-character lines
    n = b64.count("\n")
    print(f"{len(files)} files, {len(blob) / 1024:.0f} KB packed, {n} lines; about {len(b64) / 11000:.0f} s at 115200 baud")

    fd = open_port(dev)
    send(fd, "\r\n"); drain(fd, 1.0, show=False)
    send(fd, f"stty -echo; mkdir -p {target} && cd {target} && cat > /tmp/semg_upload.b64\r\n")
    drain(fd, 1.0, show=False)
    t0 = time.time()
    lines = b64.splitlines(keepends=True)
    for i, line in enumerate(lines):
        send(fd, line)
        if i % 200 == 0:
            print(f"\r  sent {i}/{n} lines ({time.time() - t0:.0f} s)", end="", flush=True)
    send(fd, "\x04")                               # Ctrl-D ends cat
    drain(fd, 1.0, show=False)
    print(f"\r  sent {n}/{n} lines ({time.time() - t0:.0f} s)        ")
    send(fd, "stty echo; base64 -d /tmp/semg_upload.b64 > /tmp/semg_upload.tgz && md5sum /tmp/semg_upload.tgz "
             f"&& tar xzf /tmp/semg_upload.tgz -C {target} && rm /tmp/semg_upload.b64 /tmp/semg_upload.tgz && ls -l {target}\r\n")
    out = drain(fd, 8.0)
    print("\n" + ("OK: checksum matches, files unpacked" if md5.encode() in out else
                  f"CHECK: expected md5 {md5} not seen above - run the command again or send the output"))

if __name__ == "__main__":
    main()
