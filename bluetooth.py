import serial
import time

class BluetoothSender:
    def __init__(self, port="COM13", baud=115200):
        self.ser = serial.Serial(port, baud, timeout=1)
        time.sleep(2)
        self.last = ""
        self.last_time = 0
        self.cooldown = 0.5

    def send(self, wrong):
        now = time.time()
        msg = "".join(map(str, wrong))

        if msg != self.last and msg != "" and (now-self.last_time)>self.cooldown:
            self.ser.write((msg+"\n").encode())
            self.last = msg
            self.last_time = now

        if msg == "" and self.last != "":
            self.ser.write(b"X\n")
            self.last = ""
            self.last_time = now