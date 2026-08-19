include RBA

gds = $gds
out = $out
max_shapes = ($max_shapes || "200000").to_i

raise "missing -rd gds=<path>" if !gds || gds.empty?
raise "missing -rd out=<path>" if !out || out.empty?

layout = Layout::new
layout.read(gds)
top = layout.top_cell
dbu = layout.dbu
bbox = top.bbox

layers = [
  [235, 4, "#7a7f86", "nwell"],
  [65, 20, "#8b5cf6", "diff"],
  [66, 20, "#2dd4bf", "poly"],
  [67, 20, "#9ca3af", "locali"],
  [68, 20, "#f97316", "metal1"],
  [69, 20, "#22c55e", "metal2"],
  [70, 20, "#38bdf8", "metal3"],
  [71, 20, "#facc15", "metal4"],
  [72, 20, "#e879f9", "metal5"],
  [64, 20, "#ef4444", "licon/diff"]
]

width = 1800.0
height = 650.0
margin = 35.0
scale = [(width - 2 * margin) / bbox.width, (height - 2 * margin) / bbox.height].min
chip_w = bbox.width * scale
chip_h = bbox.height * scale
ox = (width - chip_w) / 2
oy = (height - chip_h) / 2

def sx(x, bbox, ox, scale)
  ox + (x - bbox.left) * scale
end

def sy(y, bbox, oy, chip_h, scale)
  oy + chip_h - (y - bbox.bottom) * scale
end

File.open(out, "w") do |f|
  f.puts "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"#{width.to_i}\" height=\"#{height.to_i}\" viewBox=\"0 0 #{width.to_i} #{height.to_i}\">"
  f.puts "<rect width=\"100%\" height=\"100%\" fill=\"#05070a\"/>"
  f.puts "<text x=\"#{ox}\" y=\"24\" fill=\"#e5e7eb\" font-family=\"Arial\" font-size=\"18\" font-weight=\"700\">Full final GDS view: #{top.name}</text>"
  f.puts "<text x=\"#{ox}\" y=\"46\" fill=\"#9ca3af\" font-family=\"Arial\" font-size=\"12\">#{(bbox.width * dbu).round(3)} x #{(bbox.height * dbu).round(3)} um, polygons sampled by display layer</text>"
  f.puts "<rect x=\"#{ox}\" y=\"#{oy}\" width=\"#{chip_w}\" height=\"#{chip_h}\" fill=\"#111827\" stroke=\"#d1d5db\" stroke-width=\"1\"/>"

  total = 0
  layer_counts = []
  layers.each do |layer_num, datatype, color, name|
    break if total >= max_shapes
    layer_index = layout.layer(layer_num, datatype)
    count = 0
    f.puts "<g id=\"#{name}\" opacity=\"0.62\" fill=\"#{color}\">"
    top.begin_shapes_rec(layer_index).each do |shape|
      break if total >= max_shapes
      next unless shape.is_box? || shape.is_polygon? || shape.is_path?
      poly = shape.is_path? ? shape.path.polygon : shape.polygon
      pts = poly.each_point_hull.map do |p|
        "#{sx(p.x, bbox, ox, scale).round(2)},#{sy(p.y, bbox, oy, chip_h, scale).round(2)}"
      end
      next if pts.length < 3
      f.puts "<polygon points=\"#{pts.join(' ')}\"/>"
      count += 1
      total += 1
    end
    f.puts "</g>"
    layer_counts << [name, color, count]
  end

  lx = ox
  ly = oy + chip_h + 26
  layer_counts.each do |name, color, count|
    f.puts "<rect x=\"#{lx}\" y=\"#{ly - 11}\" width=\"16\" height=\"10\" fill=\"#{color}\" opacity=\"0.9\"/>"
    f.puts "<text x=\"#{lx + 22}\" y=\"#{ly}\" fill=\"#d1d5db\" font-family=\"Arial\" font-size=\"12\">#{name} #{count}</text>"
    lx += 150
    if lx > width - 180
      lx = ox
      ly += 20
    end
  end
  f.puts "<text x=\"#{width - ox}\" y=\"#{height - 14}\" fill=\"#9ca3af\" font-family=\"Arial\" font-size=\"12\" text-anchor=\"end\">rendered shapes: #{total}</text>"
  f.puts "</svg>"
end
