#!/usr/bin/python3
"""Show known launcher errors for a desktop launch; no device or ROS access."""
import os
import sys


def main():
    message = sys.argv[1]
    print(message, file=sys.stderr)
    if os.environ.get('BALLOON_LAUNCH_GUI_ERRORS') != '1' or not (
            os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        return
    try:
        from PyQt5 import QtCore, QtWidgets
        app = QtWidgets.QApplication([])
        dialog = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning,
                                       '풍선 관제 · 실행 확인', '', QtWidgets.QMessageBox.Ok)
        dialog.setTextFormat(QtCore.Qt.PlainText)
        dialog.setText(message)
        dialog.exec_()
    except (ImportError, RuntimeError):
        pass  # The terminal error above remains available without Qt.


if __name__ == '__main__':
    main()
