"""Brand assets and compact line icons for the desktop interface."""
from pathlib import Path

from PySide6.QtCore import QByteArray
from PySide6.QtGui import QIcon, QPixmap

ASSETS = Path(__file__).resolve().parents[1] / "assets"

_PATHS = {
    "folder": '<path d="M3 7h7l2 2h9v10H3z"/><path d="M3 7V5h7l2 2h7v2"/>',
    "play": '<path d="M8 4l12 8-12 8z"/>',
    "save": '<path d="M4 3h14l3 3v15H3V3z"/><path d="M7 3v6h10V3M7 21v-8h10v8"/>',
    "export": '<path d="M12 16V3m-5 5 5-5 5 5M4 15v6h16v-6"/>',
    "settings": '<circle cx="12" cy="12" r="4"/><path d="M12 2v3m0 14v3M2 12h3m14 0h3M5 5l2 2m10 10 2 2M19 5l-2 2M7 17l-2 2"/>',
    "search": '<circle cx="10" cy="10" r="6"/><path d="m15 15 6 6"/>',
    "close": '<path d="m6 6 12 12M18 6 6 18"/>',
}


def icon(name: str, color: str = "#c4d4dc") -> QIcon:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round">{_PATHS[name]}</svg>'
    )
    pixmap = QPixmap()
    pixmap.loadFromData(QByteArray(svg.encode()), "SVG")
    return QIcon(pixmap)


def stylesheet() -> str:
    return (ASSETS / "theme.qss").read_text(encoding="utf-8")
