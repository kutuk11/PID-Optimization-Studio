"""PID Optimization Studio – masaüstü giriş noktası."""
import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QPalette, QColor
from ui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    palette=QPalette()
    for role,color in {'Window':'#f5f7fa','WindowText':'#172b3b','Base':'#ffffff','AlternateBase':'#edf2f6','Text':'#172b3b','Button':'#e8eef3','ButtonText':'#172b3b','Highlight':'#087f8c','HighlightedText':'#ffffff','ToolTipBase':'#ffffff','ToolTipText':'#172b3b','PlaceholderText':'#66788b'}.items():
        palette.setColor(getattr(QPalette.ColorRole,role),QColor(color))
    app.setPalette(palette)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
