# serial_test.py
import time, sys, serial

PORT = "COM7"  # <-- change to your exact port if different
BAUD = 115200

def read_all_lines(ser, window=2.0):
    """Read whatever the UNO sends for up to 'window' seconds."""
    end = time.time() + window
    lines = []
    while time.time() < end:
        n = ser.in_waiting
        if n:
            chunk = ser.read(n).decode(errors="ignore")
            lines.append(chunk)
        time.sleep(0.05)
    text = "".join(lines)
    if text.strip():
        print("[RX]\n" + text.strip())
    else:
        print("[RX] (no data)")
    return text

ser = serial.Serial(PORT, BAUD, timeout=0.1)
print(f"Opened {PORT} @ {BAUD}")
time.sleep(2.0)  # UNO auto-resets on open

print("Draining boot/hello...")
read_all_lines(ser, window=1.5)

def try_cmd(cmd, endings=(b"\n", b"\r\n")):
    for e in endings:
        msg = cmd + e
        print(f"TX: {msg!r}")
        ser.write(msg)
        read_all_lines(ser, window=1.0)

print("Trying 'P0' and 'P 0' with \\n and \\r\\n")
try_cmd(b"P0")
time.sleep(0.5)
try_cmd(b"P 0")

print("Holding 3s...")
time.sleep(3.0)

print("Sending 'R'")
try_cmd(b"R")

ser.close()
print("Done.")
