"""Render and edit transcript text in logical Unicode order."""
from __future__ import annotations

import unicodedata

from PySide6.QtCore import Qt
from PySide6.QtCore import QPointF, QRectF, QSize
from PySide6.QtGui import QColor, QAbstractTextDocumentLayout, QPalette, QTextCursor, QTextDocument, QTextOption
from PySide6.QtWidgets import QApplication, QPlainTextEdit, QStyle, QStyledItemDelegate, QStyleOptionViewItem


def paragraph_direction(text: str) -> Qt.LayoutDirection:
    """Keep Darija paragraphs RTL even when they begin with a French word."""
    rtl = ltr = 0
    for character in text:
        direction = unicodedata.bidirectional(character)
        if direction in ("R", "AL"):
            rtl += 1
        elif direction == "L":
            ltr += 1
    return Qt.LayoutDirection.RightToLeft if rtl and rtl >= ltr else Qt.LayoutDirection.LeftToRight


def reading_runs(text: str) -> list[tuple[str, Qt.LayoutDirection]]:
    """Split at script changes without changing or losing any source characters."""
    runs = []
    start = 0
    current = None
    for index, character in enumerate(text):
        bidi = unicodedata.bidirectional(character)
        direction = (Qt.LayoutDirection.RightToLeft if bidi in ('R', 'AL') else
                     Qt.LayoutDirection.LeftToRight if bidi == 'L' else None)
        if direction is None:
            continue
        if current is not None and direction != current:
            runs.append((text[start:index], current))
            start = index
        current = direction
    if text:
        runs.append((text[start:], current or Qt.LayoutDirection.LeftToRight))
    return runs


def set_paragraph_directions(document: QTextDocument) -> None:
    block = document.begin()
    while block.isValid():
        direction = paragraph_direction(block.text())
        cursor = QTextCursor(block)
        fmt = block.blockFormat()
        fmt.setLayoutDirection(direction)
        fmt.setAlignment(Qt.AlignmentFlag.AlignRight if direction == Qt.LayoutDirection.RightToLeft
                         else Qt.AlignmentFlag.AlignLeft)
        cursor.setBlockFormat(fmt)
        block = block.next()


def configure_text_direction(editor: QPlainTextEdit) -> None:
    """Let Qt resolve each paragraph's bidi runs without modifying its text."""
    editor.setLayoutDirection(Qt.LayoutDirection.LayoutDirectionAuto)
    text_option = editor.document().defaultTextOption()
    text_option.setTextDirection(Qt.LayoutDirection.LayoutDirectionAuto)
    text_option.setAlignment(Qt.AlignmentFlag.AlignLeading)
    editor.document().setDefaultTextOption(text_option)


class MixedTextDelegate(QStyledItemDelegate):
    """Keep Arabic and Latin runs in their original order in the range table."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mode = "plain"

    def set_mode(self, mode):
        self.mode = mode

    def _flow_layout(self, option, width):
        runs = reading_runs(option.text)
        if len(runs) < 2:
            return None
        width = max(40, width)
        placements = []
        used, y, line_height = 0, 0, 0
        arrow_width = max(24, option.fontMetrics.horizontalAdvance('⬅️') + 4)
        for number, (text, direction) in enumerate(runs, 1):
            document = QTextDocument()
            document.setDocumentMargin(0)
            document.setDefaultFont(option.font)
            document.setPlainText(text.strip())
            cursor = QTextCursor(document)
            cursor.select(QTextCursor.SelectionType.Document)
            fmt = cursor.blockFormat()
            fmt.setLayoutDirection(direction)
            fmt.setAlignment(Qt.AlignmentFlag.AlignRight if direction == Qt.LayoutDirection.RightToLeft
                             else Qt.AlignmentFlag.AlignLeft)
            cursor.mergeBlockFormat(fmt)
            arrow = arrow_width if number > 1 and self.mode == "arabic" else 0
            content_width = max(1, min(width - arrow - 4, int(document.idealWidth() + 1)))
            document.setTextWidth(content_width)
            box_width = content_width + arrow + 4
            box_height = max(option.fontMetrics.height(), int(document.size().height() + 1)) + 4
            if used and used + box_width > width:
                used, y, line_height = 0, y + line_height + 4, 0
            placements.append((QRectF(width - used - box_width, y, box_width, box_height),
                               number, arrow, document, direction))
            used += box_width + 4
            line_height = max(line_height, box_height)
        return placements, y + line_height

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.direction = paragraph_direction(option.text)
        option.displayAlignment = Qt.AlignmentFlag.AlignLeading | Qt.AlignmentFlag.AlignVCenter

    def _document(self, option, width):
        document = QTextDocument()
        document.setDocumentMargin(0)
        document.setDefaultFont(option.font)
        text_option = document.defaultTextOption()
        text_option.setTextDirection(Qt.LayoutDirection.LayoutDirectionAuto)
        text_option.setAlignment(Qt.AlignmentFlag.AlignLeading)
        text_option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        document.setDefaultTextOption(text_option)
        document.setPlainText(option.text)
        set_paragraph_directions(document)
        document.setTextWidth(max(1, width))
        return document

    def _run_layout(self, option, width):
        if self.mode in ("plain", "arabic"):
            return self._flow_layout(option, width)
        runs = reading_runs(option.text)
        if len(runs) < 2:
            return None
        placements = []
        x, y, line_height = 0, 0, 0
        width = max(40, width)
        for number, (text, direction) in enumerate(runs, 1):
            document = QTextDocument()
            document.setDocumentMargin(0)
            document.setDefaultFont(option.font)
            document.setPlainText(text.strip())
            cursor = QTextCursor(document)
            cursor.select(QTextCursor.SelectionType.Document)
            fmt = cursor.blockFormat()
            fmt.setLayoutDirection(direction)
            fmt.setAlignment(Qt.AlignmentFlag.AlignRight if direction == Qt.LayoutDirection.RightToLeft
                             else Qt.AlignmentFlag.AlignLeft)
            cursor.mergeBlockFormat(fmt)
            label_width = option.fontMetrics.horizontalAdvance(str(number)) + 10
            content_width = max(1, min(width - label_width - 12, int(document.idealWidth() + 1)))
            document.setTextWidth(content_width)
            box_width = content_width + label_width + 12
            box_height = max(option.fontMetrics.height(), int(document.size().height() + 1)) + 8
            if x and x + box_width > width:
                x, y, line_height = 0, y + line_height + 5, 0
            placements.append((QRectF(x, y, box_width, box_height), number, label_width, document, direction))
            x += box_width + 5
            line_height = max(line_height, box_height)
        return placements, y + line_height

    def paint(self, painter, option, index):
        styled = QStyleOptionViewItem(option)
        self.initStyleOption(styled, index)
        layout = self._run_layout(styled, styled.rect.width() - 8)
        document = self._document(styled, styled.rect.width() - 8) if layout is None else None
        background = QStyleOptionViewItem(styled)
        background.text = ""
        style = styled.widget.style() if styled.widget else QApplication.style()
        painter.save()
        try:
            style.drawControl(QStyle.ControlElement.CE_ItemViewItem, background, painter, styled.widget)
            painter.setClipRect(styled.rect)
            painter.translate(styled.rect.topLeft().x() + 4, styled.rect.topLeft().y() + 2)
            context = QAbstractTextDocumentLayout.PaintContext()
            context.palette = styled.palette
            if styled.state & QStyle.StateFlag.State_Selected:
                context.palette.setColor(QPalette.ColorRole.Text, styled.palette.highlightedText().color())
            if layout is None:
                document.documentLayout().draw(painter, context)
            else:
                for rect, number, label_width, run_doc, direction in layout[0]:
                    painter.save()
                    if self.mode in ("plain", "arabic"):
                        painter.setPen(context.palette.color(QPalette.ColorRole.Text))
                        if label_width:
                            painter.drawText(QRectF(rect.right() - label_width, rect.y(), label_width, rect.height()),
                                             Qt.AlignmentFlag.AlignCenter, '⬅️')
                        painter.translate(rect.x() + 2, rect.y() + 2)
                        run_doc.documentLayout().draw(painter, context)
                        painter.restore()
                        continue
                    painter.setPen(QColor('#47706f') if direction == Qt.LayoutDirection.RightToLeft else QColor('#526b83'))
                    painter.drawRoundedRect(rect, 4, 4)
                    painter.setPen(context.palette.color(QPalette.ColorRole.Text))
                    painter.drawText(QRectF(rect.x() + 3, rect.y() + 4, label_width, styled.fontMetrics.height()),
                                     Qt.AlignmentFlag.AlignCenter, str(number))
                    painter.translate(rect.x() + label_width + 8, rect.y() + 4)
                    run_doc.documentLayout().draw(painter, context)
                    painter.restore()
        finally:
            painter.restore()

    def sizeHint(self, option, index):
        styled = QStyleOptionViewItem(option)
        self.initStyleOption(styled, index)
        table = self.parent()
        width = table.columnWidth(index.column()) if hasattr(table, "columnWidth") else styled.rect.width()
        layout = self._run_layout(styled, width - 8)
        height = layout[1] if layout else self._document(styled, width - 8).size().height()
        return QSize(max(1, width), max(styled.fontMetrics.height() + 4, int(height + 5)))

    def createEditor(self, parent, option, index):
        editor = QPlainTextEdit(parent)
        configure_text_direction(editor)
        editor.setTabChangesFocus(True)
        return editor

    def setEditorData(self, editor, index):
        editor.setPlainText(index.data(Qt.ItemDataRole.EditRole) or "")
        set_paragraph_directions(editor.document())
        editor.document().setModified(False)

    def setModelData(self, editor, model, index):
        model.setData(index, editor.toPlainText(), Qt.ItemDataRole.EditRole)
