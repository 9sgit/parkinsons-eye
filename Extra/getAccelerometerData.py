import serial
import time

class ArduinoDataCollector:
    def __init__(self, port, baudrate=115200):
        self.port = port
        self.baudrate = baudrate
        self.ser = None
        self.allDdata = []  # List of (x, y, z) tuples
    
    def connect(self):
        self.ser = serial.Serial(self.port, self.baudrate, timeout=1)
        time.sleep(2)
        self.ser.reset_input_buffer()
    
    def read_line(self):
        return self.ser.readline().decode('utf-8').strip()
    
    def collect_data(self):
        while True:
            line = self.read_line()
            
            # Wait for button press
            if line == "BUTTON_PRESSED":
                print("Button pressed! Collecting data...")
                self.allData = []  # Reset data list
                
                # Collect 10 seconds of data
                while True:
                    xLine = None
                    yLine = None
                    zLine = None
                    
                    # Read X, Y, Z lines
                    for _ in range(10):
                        line = self.read_line()
                        
                        if line.startswith("X:"):
                            xLine = line
                        elif line.startswith("Y:"):
                            yLine = line
                        elif line.startswith("Z:"):
                            zLine = line
                        elif line == "COLLECTION_COMPLETE":
                            print(f"Collection complete! Total samples: {len(self.allData)}")
                            return
                        
                        # Got all three lines
                        if xLine and yLine and zLine:
                            # Parse data
                            xValues = [float(v) for v in xLine[2:].split(',')]
                            yValues = [float(v) for v in yLine[2:].split(',')]
                            zValues = [float(v) for v in zLine[2:].split(',')]
                            
                            # Store as tuple
                            self.allData.append((xValues, yValues, zValues))
                            print(f"Received second {len(self.allData)}/10")
                            break
    
    def get_data(self):
        """Return collected data"""
        return self.all_data
    
    def close(self):
        """Close connection"""
        if self.ser:
            self.ser.close()


def main():
    PORT = '/dev/cu.usbmodem101'
    
    collector = ArduinoDataCollector(port=PORT)
    collector.connect()
    
    try:
        collector.collect_data()
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        collector.close()


if __name__ == "__main__":
    main()