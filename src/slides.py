"""
Drawing helpers for the slide deck (create_ppt.py): one theme, one title style,
text, pictures, cards, stat callouts, tables and native charts.
"""

from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from PIL import Image

from src.config import MODEL_COLORS as CONFIG_MODEL_COLORS

SLIDE_WIDTH, SLIDE_HEIGHT = 13.333, 7.5
MARGIN = 0.6
CONTENT_TOP = 1.75
HEADING_FONT, BODY_FONT = 'Cambria', 'Calibri'

INK = '1B1F2A'       # dark slides
TEXT = '1A1D23'
MUTED = '5B6270'
PANEL = 'F2F4F7'
WHITE = 'FFFFFF'
FAKE = 'C8553D'      # red-orange: fake, warnings
REAL = '2A9D8F'      # teal: real, good outcomes
HIGHLIGHT = 'E9C46A'
MODEL_COLORS = {name: color.lstrip('#') for name, color in CONFIG_MODEL_COLORS.items()}  # python-pptx wants hex without '#'


def rgb(hex_color):
    return RGBColor.from_string(hex_color)


def new_slide(presentation, dark=False, notes=''):
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])  # blank layout
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(INK if dark else WHITE)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def add_text(slide, paragraphs, x, y, w, h, size=16, color=TEXT, bold=False, font=BODY_FONT,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, bullets=False, space_after=6):
    """paragraphs: a string, or a list whose items are strings or lists of (text, {'bold','color','size'}) runs."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for index, paragraph_content in enumerate([paragraphs] if isinstance(paragraphs, str) else paragraphs):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_after = Pt(space_after)
        runs = [(paragraph_content, {})] if isinstance(paragraph_content, str) else paragraph_content
        if bullets:
            runs = [('•  ', {'color': MUTED})] + runs
        for text, style in runs:
            run = paragraph.add_run()
            run.text = text
            run.font.name = font
            run.font.size = Pt(style.get('size', size))
            run.font.bold = style.get('bold', bold)
            run.font.color.rgb = rgb(style.get('color', color))
    return box


def add_title(slide, title, section, dark=False):
    """Section tag (the deck's repeated motif) above a 36 pt title at the same place on every content slide."""
    tag_width = 0.25 + 0.11 * len(section)
    tag = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(MARGIN), Inches(0.42), Inches(tag_width), Inches(0.32))
    tag.fill.solid()
    tag.fill.fore_color.rgb = rgb(HIGHLIGHT if dark else INK)
    tag.line.fill.background()
    tag.shadow.inherit = False
    tag_frame = tag.text_frame
    tag_frame.margin_top = tag_frame.margin_bottom = 0
    run = tag_frame.paragraphs[0].add_run()
    run.text = section.upper()
    run.font.name, run.font.size, run.font.bold = BODY_FONT, Pt(11), True
    run.font.color.rgb = rgb(INK if dark else WHITE)
    tag_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    add_text(slide, title, MARGIN, 0.85, SLIDE_WIDTH - 2 * MARGIN, 0.8, size=36, bold=True, font=HEADING_FONT,
             color=WHITE if dark else TEXT)


def add_card(slide, x, y, w, h, fill=PANEL):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.06
    card.fill.solid()
    card.fill.fore_color.rgb = rgb(fill)
    card.line.fill.background()
    card.shadow.inherit = False
    return card


def add_picture(slide, path, x, y, w, h, description):
    """Largest fit of the picture inside the box, centred, with alt text for screen readers."""
    with Image.open(path) as image:
        aspect = image.width / image.height
    width, height = (w, w / aspect) if w / h < aspect else (h * aspect, h)
    picture = slide.shapes.add_picture(str(path), Inches(x + (w - width) / 2), Inches(y + (h - height) / 2),
                                       Inches(width), Inches(height))
    picture._element.nvPicPr.cNvPr.set('descr', description)
    return picture


def add_stat(slide, x, y, w, value, label, color=TEXT, value_size=44, label_color=MUTED):
    add_text(slide, value, x, y, w, 0.85, size=value_size, bold=True, color=color, font=HEADING_FONT)
    add_text(slide, label, x, y + 0.85, w, 0.7, size=14, color=label_color)


def add_table(slide, rows, columns, x, y, widths, size=14, highlight_column=None):
    """rows: list of dicts keyed by the column names; first row is the header."""
    shape = slide.shapes.add_table(len(rows) + 1, len(columns), Inches(x), Inches(y),
                                   Inches(sum(widths)), Inches(0.4 * (len(rows) + 1)))
    table = shape.table
    for index, width in enumerate(widths):
        table.columns[index].width = Inches(width)
    for row_index, values in enumerate([dict(zip(columns, columns))] + rows):
        for column_index, column in enumerate(columns):
            cell = table.cell(row_index, column_index)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.fill.solid()
            is_header = row_index == 0
            cell.fill.fore_color.rgb = rgb(INK if is_header else (PANEL if row_index % 2 == 0 else WHITE))
            frame = cell.text_frame
            frame.word_wrap = True
            run = frame.paragraphs[0].add_run()
            run.text = str(values[column])
            run.font.name = BODY_FONT
            run.font.size = Pt(size if column_index < len(columns) - 1 or is_header else size - 2)
            run.font.bold = is_header or column_index == 0 or column == highlight_column
            run.font.color.rgb = rgb(WHITE if is_header else (MUTED if column == columns[-1] else TEXT))
    return table


def style_chart(chart, title, value_format='0%', legend=True, maximum=None, minimum=None):
    chart.has_title = True
    chart.chart_title.text_frame.text = title
    title_font = chart.chart_title.text_frame.paragraphs[0].runs[0].font
    title_font.size, title_font.bold, title_font.name = Pt(16), True, BODY_FONT
    title_font.color.rgb = rgb(TEXT)
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size, chart.legend.font.name = Pt(13), BODY_FONT
    for axis in (chart.category_axis, chart.value_axis):
        axis.tick_labels.font.size, axis.tick_labels.font.name = Pt(13), BODY_FONT
        axis.tick_labels.font.color.rgb = rgb(MUTED)
        axis.format.line.color.rgb = rgb('C9CDD4')
    chart.value_axis.tick_labels.number_format = value_format
    chart.value_axis.tick_labels.number_format_is_linked = False
    chart.value_axis.has_major_gridlines = True
    chart.value_axis.major_gridlines.format.line.color.rgb = rgb('E3E6EB')
    if maximum is not None:
        chart.value_axis.maximum_scale = maximum
    if minimum is not None:
        chart.value_axis.minimum_scale = minimum


def add_chart(slide, chart_type, categories, series, x, y, w, h, title, colors, value_format='0%',
              maximum=None, minimum=None, labels=False):
    """series: list of (name, values); colors: one hex per series."""
    data = CategoryChartData()
    data.categories = categories
    for name, values in series:
        data.add_series(name, values)
    chart = slide.shapes.add_chart(chart_type, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    style_chart(chart, title, value_format, legend=len(series) > 1, maximum=maximum, minimum=minimum)
    for plot_series, color in zip(chart.series, colors):
        if chart_type in (XL_CHART_TYPE.LINE_MARKERS, XL_CHART_TYPE.LINE):
            plot_series.format.line.color.rgb = rgb(color)
            plot_series.format.line.width = Pt(2.5)
            plot_series.marker.format.fill.solid()
            plot_series.marker.format.fill.fore_color.rgb = rgb(color)
            plot_series.marker.format.line.color.rgb = rgb(color)
            plot_series.smooth = False
        else:
            plot_series.invert_if_negative = False  # PowerPoint otherwise draws negative bars white
            plot_series.format.fill.solid()
            plot_series.format.fill.fore_color.rgb = rgb(color)
    if chart_type not in (XL_CHART_TYPE.LINE_MARKERS, XL_CHART_TYPE.LINE):
        chart.plots[0].gap_width = 60  # wide enough bars for their value labels
    # Category labels at the bottom edge, not on the zero line, which sits at the top for negative values
    chart.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if labels:
        plot = chart.plots[0]
        plot.has_data_labels = True
        plot.data_labels.number_format = value_format
        plot.data_labels.number_format_is_linked = False
        plot.data_labels.font.size, plot.data_labels.font.name = Pt(12), BODY_FONT
        plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    return chart
