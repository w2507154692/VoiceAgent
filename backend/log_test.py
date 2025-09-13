from langchain_core.messages import HumanMessage
import asyncio
import pandas as pd
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from RAG import arun

# 存储每条测试问题及对应的预处理结果、知识库检索结果和回答
df = pd.DataFrame(columns=["number", "query", "processed", "quotes", "answer"])

def collect_data(values):
    global df
    if len(df) == 0:
        new_number = 1
    else:
        new_number = df["number"].max() + 1

    processed = [f"{k}:{v}" for k, v in values["processed"].items()]
    if len(processed) == 1:
        processed.append("/")
    if len(values["quotes"]) == 1:
        values["quotes"].append("/")

    new_info = {
        "number": new_number,
        "query": values["messages"][-1].content,
        "processed": processed,
        "quotes": values["quotes"],
        "answer": values["output"]
    }
    print(new_info)
    df = pd.concat([df, pd.DataFrame([new_info])], ignore_index=True)


def save_to_xlsx(df, filename, height):
    # 写入表格
    expanded = []
    for _, row in df.iterrows():
        for i in range(height):
            # 安全地获取 processed 的值
            processed_0 = row["processed"][0] if len(row["processed"]) > 0 else ""
            processed_1 = row["processed"][1] if len(row["processed"]) > 1 else ""

            # 安全地获取 quotes 的值
            quotes_0 = row["quotes"][0] if len(row["quotes"]) > 0 else ""
            quotes_1 = row["quotes"][1] if len(row["quotes"]) > 1 else ""

            if i == 0:
                expanded.append([row["number"], row["query"], processed_0, quotes_0, row["answer"]])
            elif i == height // 2:
                expanded.append(["", "", processed_1, quotes_1, ""])
            else:
                expanded.append(["", "", "", "", ""])
    pd.DataFrame(
        expanded,
        columns=["编号", "问题", "预处理结果", "知识库检索结果", "回答"],
    ).to_excel(filename, index=False)

    wb = openpyxl.load_workbook(filename)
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
            cell.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')

    for i in range(2, 2 + df.shape[0] * height):
        ws.row_dimensions[i].height = 26
    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 64
    ws.column_dimensions["C"].width = 64
    ws.column_dimensions["D"].width = 128
    ws.column_dimensions["E"].width = 64

    wb.save(filename)
    print("已保存。")



# 主程序，测试入口
async def main():
    with open("测试问题1.txt", 'r', encoding="utf-8") as f:
        querys = f.readlines()
    querys = [line.rstrip('\n') for line in querys]

    i = 1
    for query in querys:
        messages = [HumanMessage(content=query)]
        async for type, chunk in arun(messages):
            if type == 'values':
                collect_data(chunk)
        i = i + 1
        if i == 3:
            break

    save_to_xlsx(df, "test.xlsx", 20)


# 如果作为主程序执行，运行 main 协程
if __name__ == "__main__":
    asyncio.run(main())