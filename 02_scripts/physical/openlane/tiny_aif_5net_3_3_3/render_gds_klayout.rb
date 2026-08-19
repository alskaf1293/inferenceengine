include RBA

gds = $gds
out = $out
width = ($width || "2400").to_i
height = ($height || "900").to_i

raise "missing -rd gds=<path>" if !gds || gds.empty?
raise "missing -rd out=<path>" if !out || out.empty?

app = Application.instance
mw = app.main_window
mw.load_layout(gds, 0)
view = mw.current_view

view.max_hier
view.each_layer do |layer|
  layer.visible = true
end
view.zoom_fit
view.save_image(out, width, height)

app.exit(0)
