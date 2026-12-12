# main.py -- the single entry point of the GUI application

# pio run -t upload
# pio device monitor --port /dev/ttyUSB0
#pack: pyinstaller -y --clean --onedir --name YuEEG_GUI --paths . --hidden-import mainwindow --exclude-module PyQt6 --exclude-module PySide6 --exclude-module PySide2 --exclude-module torch --exclude-module torchvision --exclude-module torchaudio --exclude-module OpenGL --exclude-module pyqtgraph.opengl main.py
# CONFIG3 changed from 0xE0 to 0xE4 to fully disable the BIAS amplifier (PD_BIAS=1). BIAS_SENSP and BIAS_SENSN are set to 0x00, so no channel is connected to the BIAS summing circuit.
import sys
import asyncio
from PyQt5.QtWidgets import QApplication
from qasync import QEventLoop

# Application main window class
from mainwindow import MainWindow


def main():
    """
    Application entry point: create QApplication + qasync event loop + start the main window
    """
    # (1) Create the QApplication (must come first)
    if "--offline-check" in sys.argv:
        app = QApplication([])
        window = MainWindow(auto_connect=False)
        app.processEvents()
        print(f"Offline window initialized: {window.windowTitle()}")
        window.close()
        return

    app = QApplication(sys.argv)

    # (2) Create the qasync event loop so asyncio and Qt work together
    loop = QEventLoop(app)
    asyncio.set_event_loop(loop)

    # (3) Create and show the main window
    window = MainWindow()
    window.show()

    # (4) Start the event loop (Qt + asyncio)
    with loop:
        loop.run_forever()


if __name__ == "__main__":
    main()