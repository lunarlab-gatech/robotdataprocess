import matplotlib
matplotlib.use('Agg')

from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
import os
import pandas as pd
from robotdataprocess.data_types.TableData import TableData
from typeguard import suppress_type_checks, TypeCheckError
from typing import List
import unittest
import unittest.mock


def _table(values: dict, index: List[str], title: str = "T") -> TableData:
    """TableData from a column-name -> values dict, titled ``title``."""
    df = pd.DataFrame(values, index=index)
    df.attrs["title"] = title
    return TableData.from_DataFrame(df)


def _texts(table: TableData) -> List[List[str]]:
    """Each cell's joined segment text, row by row."""
    rows: List[List[str]] = []
    for row_pos in range(table.df.shape[0]):
        row: List[str] = []
        for col_pos in range(table.df.shape[1]):
            row.append(''.join(seg.text for seg in table.df.iat[row_pos, col_pos]))
        rows.append(row)
    return rows


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestGetTableStyleLock(unittest.TestCase):
    """Locks the remaining named table styles and the unsupported-style error."""

    def test_toni_kensa(self):
        self.assertEqual(TableData.get_table_style(TableData.TableStyleName.TONI_KENSA), TableData.TableStyle(
            HeaderColor="#404040", HeaderTextColor='#FFFFFF', TextColor='#1A1A1A', TextFailureColor='#D2001F',
            RowColors=("#E7E7E7", "#D8D8D8")))

    def test_oviedo_high_school(self):
        self.assertEqual(TableData.get_table_style(TableData.TableStyleName.OVIEDO_HIGH_SCHOOL), TableData.TableStyle(
            HeaderColor="#C87F36", HeaderTextColor="#FFFFFF", TextColor='#141414', TextFailureColor='#CC2222',
            RowColors=("#FFEFDC", '#FCE0C0')))

    def test_every_named_style_is_distinct(self):
        styles = [TableData.get_table_style(name) for name in TableData.TableStyleName]
        self.assertEqual(len(set(styles)), len(styles))

    def test_unsupported_style(self):
        # Typeguard rejects a non-enum first; with type checks suppressed the explicit fallback raises
        with self.assertRaises(TypeCheckError):
            TableData.get_table_style("GeorgiaTech")
        with suppress_type_checks(), self.assertRaises(ValueError) as ctx:
            TableData.get_table_style("GeorgiaTech")
        self.assertEqual(str(ctx.exception), "Unsupported table style: GeorgiaTech")


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestNormalizeCellListLock(unittest.TestCase):
    """Locks the list-cell rejection in TableData._normalize_cell (typeguard catches it first)."""

    def test_list_rejected(self):
        with self.assertRaises(TypeCheckError):
            TableData._normalize_cell([1.5])
        with suppress_type_checks(), self.assertRaises(ValueError) as ctx:
            TableData._normalize_cell([1.5])
        self.assertEqual(str(ctx.exception), "TableData cells must hold a single raw value, not a list; got [1.5].")


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestSegmentsToLatexLock(unittest.TestCase):
    """Locks TableData._segments_to_latex's escaping and its underline -> bold -> color nesting order."""

    def test_each_style_and_nesting(self):
        seg = TableData.FormattedTextSegment
        cases = [
            ([seg("1.5")], "1.5"),
            ([seg("a_b%", styles=[TableData.TextStyle.UNDERLINE])], r"\underline{a\_b\%}"),
            ([seg("x", styles=[TableData.TextStyle.BOLD])], r"\textbf{x}"),
            ([seg("y", color="#A1B2C3")], r"\textcolor[HTML]{A1B2C3}{y}"),
            ([seg("z", styles=[TableData.TextStyle.BOLD, TableData.TextStyle.UNDERLINE], color="#010203")],
             r"\textcolor[HTML]{010203}{\textbf{\underline{z}}}"),
            ([seg("4", styles=[TableData.TextStyle.BOLD]), seg("/", color="#1A3055"), seg("9")],
             r"\textbf{4}\textcolor[HTML]{1A3055}{/}9"),
            ([], ""),
        ]
        for segments, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(TableData._segments_to_latex(segments), expected)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestAppendTableDataLock(unittest.TestCase):
    """Locks TableData.append_TableData's results along both axes and each of its errors."""

    def setUp(self):
        self.base = _table({"c1": [1, 2], "c2": [3, 4]}, ["r1", "r2"])

    def test_append_rows(self):
        other = _table({"c1": [5], "c2": [6]}, ["r3"])
        combined = self.base.append_TableData(other, axis=0)
        self.assertEqual(list(combined.df.index), ["r1", "r2", "r3"])
        self.assertEqual(list(combined.df.columns), ["c1", "c2"])
        self.assertEqual(_texts(combined), [["1", "3"], ["2", "4"], ["5", "6"]])
        self.assertEqual(combined.df.attrs["title"], "T")
        self.assertEqual(combined.df.iat[2, 1][0].raw_value, 6)
        self.assertEqual(list(self.base.df.index), ["r1", "r2"])

    def test_append_columns_several_tables(self):
        second = _table({"c3": [7, 8]}, ["r1", "r2"])
        third = _table({"c4": ["x", "y"]}, ["r1", "r2"])
        combined = self.base.append_TableData(second, third, axis=1)
        self.assertEqual(list(combined.df.columns), ["c1", "c2", "c3", "c4"])
        self.assertEqual(_texts(combined), [["1", "3", "7", "x"], ["2", "4", "8", "y"]])

    def test_default_axis_is_rows(self):
        combined = self.base.append_TableData(_table({"c1": [9], "c2": [10]}, ["r9"]))
        self.assertEqual(list(combined.df.index), ["r1", "r2", "r9"])

    def test_errors(self):
        cases = [
            ("bad axis", (_table({"c1": [5], "c2": [6]}, ["r3"]),), {'axis': 2}, "axis must be 0 or 1, got 2."),
            ("title", (_table({"c1": [5], "c2": [6]}, ["r3"], title="U"),), {'axis': 0},
             "All tables passed to append_TableData must share the same title."),
            ("columns differ", (_table({"c2": [6], "c1": [5]}, ["r3"]),), {'axis': 0},
             "All tables must share the same columns to append along axis=0."),
            ("index differs", (_table({"c3": [7, 8]}, ["r2", "r1"]),), {'axis': 1},
             "All tables must share the same rows (index) to append along axis=1."),
            ("duplicate rows", (_table({"c1": [5], "c2": [6]}, ["r2"]),), {'axis': 0},
             "Row labels across all tables must be unique to append along axis=0."),
            ("duplicate columns", (_table({"c2": [7, 8]}, ["r1", "r2"]),), {'axis': 1},
             "Columns across all tables must be unique to append along axis=1."),
        ]
        for name, others, kwargs, message in cases:
            with self.subTest(name), self.assertRaises(ValueError) as ctx:
                self.base.append_TableData(*others, **kwargs)
            self.assertEqual(str(ctx.exception), message)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestRenderOntoAxLayoutLock(unittest.TestCase):
    """Locks render_onto_ax's cell alignment and the fonts used to measure multi-segment cells."""

    def tearDown(self):
        plt.close('all')

    def _render(self) -> list:
        under = TableData.FormattedTextSegment("12", styles=[TableData.TextStyle.UNDERLINE])
        bold = TableData.FormattedTextSegment("7", styles=[TableData.TextStyle.BOLD])
        plain = TableData.FormattedTextSegment("/")
        table = _table({"c1": [1, 2], "c2": [3, 4]}, ["row one", "r2"])
        table.df.iat[0, 1] = [under, plain, bold]
        fig, ax = plt.subplots()
        ax.axis('off')
        fonts: list = []
        def record(*args, **kwargs):
            fonts.append(kwargs)
            return FontProperties(*args, **kwargs)
        with unittest.mock.patch('robotdataprocess.data_types.TableData.FontProperties', side_effect=record):
            table.render_onto_ax(fig, ax, font_size=9)
        return ax.tables[0], fonts

    def test_first_column_left_and_data_centered(self):
        tbl, _ = self._render()
        for row in (1, 2):
            self.assertEqual(tbl[row, 0].get_text().get_ha(), 'left')
            self.assertEqual(tbl[row, 1].get_text().get_ha(), 'center')
        self.assertEqual(tbl[0, 0].get_text().get_ha(), 'center')

    def test_multi_segment_measurement_fonts(self):
        _, fonts = self._render()
        self.assertEqual(fonts, [{'size': 9, 'weight': 'normal', 'style': 'italic'},
                                 {'size': 9, 'weight': 'normal', 'style': 'normal'},
                                 {'size': 9, 'weight': 'bold', 'style': 'normal'}])


if __name__ == "__main__":
    unittest.main()
