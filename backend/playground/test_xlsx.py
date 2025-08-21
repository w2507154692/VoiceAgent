import pandas as pd
import openpyxl
from openpyxl.styles import Alignment, PatternFill, Font

def save_to_xlsx(df, height):
    # 写入表格
    expanded = []
    for _, row in df.iterrows():
        for i in range(height):
            if i == 0:
                expanded.append([row["number"], row["query"], row["processed"][0], row["quotes"][0], row["answer"]])
            elif i == height // 2:
                expanded.append(["", "", row["processed"][1], row["quotes"][1], ""])
            else:
                expanded.append(["", "", "", "", ""])
    pd.DataFrame(
        expanded,
        columns=["编号", "问题", "预处理结果", "知识库检索结果", "回答"],
        ).to_excel("test.xlsx", index=False)

    wb = openpyxl.load_workbook("test.xlsx")
    ws = wb.active
    ws.freeze_panes = "A2"

    # 合并单元格
    col_range = {
        "编号": "A",
        "问题": "B",
        "预处理结果": "C",
        "知识库检索结果": "D",
        "回答": "E"
    }
    for idx in range(df.shape[0]):
        start = idx * height + 2
        end = start + height - 1
        c1_start, c1_end = start, start + height // 2 - 1
        c2_start, c2_end = c1_end + 1, end
        for col in ["A", "B", "C", "D", "E"]:
            if col == "C" or col == "D":
                ws.merge_cells(f"{col}{c1_start}:{col}{c1_end}")
                ws.merge_cells(f"{col}{c2_start}:{col}{c2_end}")
            else:
                ws.merge_cells(f"{col}{start}:{col}{end}")

    # 表头美化
    header_font = Font(bold=True)
    header_fill = PatternFill("solid", fgColor="E8E8E8")
    for col in range(1, 6):
        cell = ws.cell(row=1, column=col)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')
    ws.row_dimensions[1].height = height

    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(horizontal="center", vertical="center")

    for i in range(2, 2 + df.shape[0]*height):
        ws.row_dimensions[i].height = 26
    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 64
    ws.column_dimensions["C"].width = 64
    ws.column_dimensions["D"].width = 128
    ws.column_dimensions["E"].width = 64

    wb.save("test.xlsx")

df = pd.DataFrame([
        [1, "问题A", ["预处理A-1", "预处理A-2"], ["检索结果A-1", "检索结果A-2"], "答案A"],
        [2, "问题B", ["预处理B-1", "预处理B-2"], ["检索结果B-1", "检索结果B-2"], "答案B"],
    ], columns=["number", "query", "processed", "quotes", "answer"])
save_to_xlsx(df, 20)