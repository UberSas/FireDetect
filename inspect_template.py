import docx

doc = docx.Document(r'c:\Users\адмін\Downloads\2025_КП-МСШI_mkAstraKoza_8.01.docx')
print("=== STYLES ===")
for s in doc.styles:
    if s.type == docx.enum.style.WD_STYLE_TYPE.PARAGRAPH:
        print(f"Paragraph Style: '{s.name}' (id={s.style_id})")
    elif s.type == docx.enum.style.WD_STYLE_TYPE.TABLE:
        print(f"Table Style: '{s.name}' (id={s.style_id})")

print("\n=== TABLES ===")
for idx, t in enumerate(doc.tables):
    print(f"Table {idx}: {len(t.rows)}x{len(t.columns)}")
    for r_i, row in enumerate(t.rows[:4]):
        cells = [c.text.strip().replace('\n', ' ') for c in row.cells]
        print(f"  Row {r_i}: {cells}")

print("\n=== SECTIONS ===")
for idx, sec in enumerate(doc.sections):
    print(f"Section {idx}: start_type={sec.start_type}, page_width={sec.page_width.Mm:.1f}mm, page_height={sec.page_height.Mm:.1f}mm")
