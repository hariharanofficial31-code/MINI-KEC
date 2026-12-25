import io
import math

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


def _clean_excel_number(value, default=0):
    if value is None or value == "":
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default

COLUMNS = [
    "Roll_No", "Student_Name", "Course_Code",
    "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9", "Q10",
    "Part_A_Total (20)",
    "Q11_Choice", "Q11 (8)",
    "Q12_Choice", "Q12_i", "Q12_ii",
    "Q13_Choice", "Q13_i", "Q13_ii",
    "Q14_Choice", "Q14_i", "Q14_ii",
    "Part_B_Total (8)", "Part_C_Total (32)", "Part_BC_Total (40)",
    "Calculated_Total (60)", "Written_Total", "Verification_Status",
    "Source_File", "PDF_Page",
]


def build_excel_workbook(records, output_path=None):
    """Build the 60-mark worksheet with formula-based totals and verification."""
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "CAT_60_Marks"

    worksheet.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(COLUMNS))
    worksheet["A1"] = "KONGU ENGINEERING COLLEGE (AUTONOMOUS) - CAT MARKS SHEET (60-MARK PATTERN)"
    worksheet["A1"].font = Font(name="Calibri", size=13, bold=True, color="FFFFFF")
    worksheet["A1"].fill = PatternFill("solid", fgColor="1E3A8A")
    worksheet["A1"].alignment = Alignment(horizontal="center", vertical="center")
    worksheet.row_dimensions[1].height = 28

    worksheet.merge_cells(start_row=2, start_column=1, end_row=2, end_column=len(COLUMNS))
    worksheet["A2"] = (
        "Part A: 10 x 2 = 20 | Part B: 1 x 8 = 8 (Either/Or) | "
        "Part C: 2 x 16 = 32 (Either/Or, i & ii split) | Offline extraction"
    )
    worksheet["A2"].font = Font(name="Calibri", size=10, italic=True, color="1E293B")
    worksheet["A2"].fill = PatternFill("solid", fgColor="E2E8F0")
    worksheet["A2"].alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    worksheet.row_dimensions[2].height = 24

    header_fill = PatternFill("solid", fgColor="0F172A")
    total_header_fill = PatternFill("solid", fgColor="1D4ED8")
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    data_font = Font(name="Calibri", size=10, color="0F172A")
    bold_font = Font(name="Calibri", size=10, bold=True, color="0F172A")
    ok_fill = PatternFill("solid", fgColor="DCFCE7")
    ok_font = Font(name="Calibri", size=10, bold=True, color="166534")
    warn_fill = PatternFill("solid", fgColor="FEF3C7")
    warn_font = Font(name="Calibri", size=10, bold=True, color="92400E")
    zebra_fill = PatternFill("solid", fgColor="F8FAFC")
    border_side = Side(border_style="thin", color="CBD5E1")
    border = Border(left=border_side, right=border_side, top=border_side, bottom=border_side)

    worksheet.row_dimensions[3].height = 28
    for column_index, name in enumerate(COLUMNS, start=1):
        cell = worksheet.cell(row=3, column=column_index, value=name)
        cell.font = header_font
        cell.fill = total_header_fill if "Total" in name or "Status" in name else header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border

    for offset, record in enumerate(records):
        row = offset + 4
        review_status = str(
            record.get("Verification_Status") or "MANUAL REVIEW REQUIRED"
        ).replace('"', '""')
        worksheet.row_dimensions[row].height = 20
        values = [
            str(record.get("Roll_No", "") or ""),
            str(record.get("Student_Name", "") or ""),
            str(record.get("Course_Code", "26MCC11") or "26MCC11"),
            *[_clean_excel_number(record.get(f"Q{question}"), 0) for question in range(1, 11)],
            f"=SUM(D{row}:M{row})",
            str(record.get("Q11_Choice", "-") or "-"),
            _clean_excel_number(record.get("Q11"), 0),
            str(record.get("Q12_Choice", "-") or "-"),
            _clean_excel_number(record.get("Q12_i"), 0),
            _clean_excel_number(record.get("Q12_ii"), 0),
            str(record.get("Q13_Choice", "-") or "-"),
            _clean_excel_number(record.get("Q13_i"), 0),
            _clean_excel_number(record.get("Q13_ii"), 0),
            str(record.get("Q14_Choice", "-") or "-"),
            _clean_excel_number(record.get("Q14_i"), 0),
            _clean_excel_number(record.get("Q14_ii"), 0),
            f'=IF(OR(O{row}="a",O{row}="b"),P{row},0)',
            (
                f'=IF(OR(Q{row}="a",Q{row}="b"),SUM(R{row}:S{row}),0)'
                f'+IF(OR(T{row}="a",T{row}="b"),SUM(U{row}:V{row}),0)'
                f'+IF(OR(W{row}="a",W{row}="b"),SUM(X{row}:Y{row}),0)'
            ),
            f"=Z{row}+AA{row}",
            f"=N{row}+AB{row}",
            _clean_excel_number(record.get("Written_Total"), None),
            (
                f'=IF(AND(ISNUMBER(AD{row}),AC{row}<>AD{row}),"CHECK MISMATCH",'
                f'IF(AND(ISNUMBER(AD{row}),AC{row}=AD{row},'
                f'"{review_status}"="VERIFIED"),'
                '"VERIFIED",'
                f'"{review_status}"))'
            ),
            str(record.get("Source_File", "") or ""),
            _clean_excel_number(record.get("PDF_Page"), ""),
        ]

        for column_index, value in enumerate(values, start=1):
            cell = worksheet.cell(row=row, column=column_index, value=value)
            cell.border = border
            cell.alignment = Alignment(
                horizontal="left" if column_index in (1, 2, 3, 32) else "center",
                vertical="center",
            )
            cell.font = bold_font if column_index in (14, 26, 27, 28, 29, 30) else data_font
            if offset % 2:
                cell.fill = zebra_fill
            if column_index == 31:
                if record.get("Verification_Status") == "VERIFIED":
                    cell.fill, cell.font = ok_fill, ok_font
                else:
                    cell.fill, cell.font = warn_fill, warn_font

    worksheet.freeze_panes = "D4"
    widths = {
        1: 14, 2: 20, 3: 13, 14: 15, 16: 13, 26: 16,
        27: 16, 28: 18, 29: 18, 30: 14, 31: 20, 32: 24, 33: 12,
    }
    for column_index in range(1, len(COLUMNS) + 1):
        worksheet.column_dimensions[get_column_letter(column_index)].width = widths.get(column_index, 9)

    if output_path:
        workbook.save(output_path)
        return output_path

    buffer = io.BytesIO()
    workbook.save(buffer)
    buffer.seek(0)
    return buffer
