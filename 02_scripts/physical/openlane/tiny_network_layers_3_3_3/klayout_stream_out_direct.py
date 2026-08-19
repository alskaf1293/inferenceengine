import pya

if seal_gds == "NULL":
    seal_gds = None

tech = pya.Technology()
tech.load(lyt)
layout_options = tech.load_layout_options
layout_options.lefdef_config.macro_resolution_mode = 1
layout_options.lefdef_config.read_lef_with_def = False
layout_options.lefdef_config.lef_files = input_lefs.split(";")
layout_options.lefdef_config.map_file = lym

main_layout = pya.Layout()
main_layout.read(input, layout_options)

if clear_cells != "0":
    top_cell_index = main_layout.cell(design_name).cell_index()
    for cell in main_layout.each_cell():
        if cell.cell_index() != top_cell_index and not cell.name.startswith("VIA"):
            cell.clear()

for gds in input_gds_files.split(";"):
    main_layout.read(gds)

top_only_layout = pya.Layout()
top_only_layout.dbu = main_layout.dbu
top = top_only_layout.create_cell(design_name)
top.copy_tree(main_layout.cell(design_name))

missing_gds = []
for cell in top_only_layout.each_cell():
    if cell.is_empty():
        missing_gds.append(cell.name)
if missing_gds:
    raise Exception("Missing GDS cells: " + ", ".join(missing_gds))

if seal_gds is not None:
    top_cell = top_only_layout.top_cell()
    top_only_layout.read(seal_gds)
    for cell in top_only_layout.top_cells():
        if cell != top_cell:
            top.insert(pya.CellInstArray(cell.cell_index(), pya.Trans()))

top_only_layout.write(output)
