#!/usr/bin/env python3
"""Insert antenna diode cells on an explicit list of instance/pin targets."""

import os
import sys
from pathlib import Path

import click
import odb

scripts_dir = os.environ.get("SCRIPTS_DIR")
if scripts_dir:
    sys.path.insert(0, str(Path(scripts_dir) / "odbpy"))

from reader import click_odb  # type: ignore  # noqa: E402


def pin_xy(iterm):
    found, x, y = iterm.getAvgXY()
    if found:
        return x, y
    inst = iterm.getInst()
    return inst.getLocation()


def net_has_named_diode(net, diode_cell, diode_pin):
    for iterm in net.getITerms():
        if iterm.getInst().getMaster().getConstName() != diode_cell:
            continue
        if iterm.getMTerm().getConstName() == diode_pin:
            return True
    return False


def output_iterms(inst):
    return [iterm for iterm in inst.getITerms() if iterm.getMTerm().getIoType() == "OUTPUT"]


def driver_iterm(net):
    outputs = [iterm for iterm in net.getITerms() if iterm.getMTerm().getIoType() == "OUTPUT"]
    if len(outputs) == 1:
        return outputs[0]
    return None


def safe_odb_name(name):
    return (
        name.replace("[", "_")
        .replace("]", "_")
        .replace("/", "_")
        .replace(".", "_")
        .replace("\\", "_")
    )


def read_targets(path):
    targets = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "/" not in line:
            raise ValueError(f"target must be INST/PIN, got {line!r}")
        inst, pin = line.rsplit("/", 1)
        targets.append((inst, pin))
    return targets


@click.group()
def cli():
    pass


@click.command("place")
@click.option("--targets", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--diode-cell", default="sky130_fd_sc_hd__diode_2")
@click.option("--diode-pin", default="DIODE")
@click.option("--prefix", default="TARGETDIODE")
@click.option("--skip-existing-net-diode/--allow-duplicate-net-diode", default=True)
@click_odb
def place(reader, targets, diode_cell, diode_pin, prefix, skip_existing_net_diode):
    block = reader.block
    diode_master = block.getDataBase().findMaster(diode_cell)
    if diode_master is None:
        raise click.ClickException(f"missing diode master {diode_cell}")

    inserted = 0
    skipped = 0
    missing = []
    occurrences = {}
    for inst_name, pin_name in read_targets(targets):
        target_key = (inst_name, pin_name)
        target_count = occurrences.get(target_key, 0)
        occurrences[target_key] = target_count + 1

        inst = block.findInst(inst_name)
        if inst is None:
            missing.append(f"{inst_name}/{pin_name}: missing inst")
            continue
        iterm = inst.findITerm(pin_name)
        if iterm is None:
            missing.append(f"{inst_name}/{pin_name}: missing pin")
            continue
        net = iterm.getNet()
        if net is None:
            missing.append(f"{inst_name}/{pin_name}: no net")
            continue
        if skip_existing_net_diode and net_has_named_diode(net, diode_cell, diode_pin):
            skipped += 1
            continue

        diode_suffix = "" if target_count == 0 else f"_DUP{target_count}"
        diode_name = f"{prefix}_{inst_name}_{pin_name}{diode_suffix}".replace("[", "_").replace("]", "_").replace("/", "_")
        if block.findInst(diode_name) is not None:
            skipped += 1
            continue

        diode_inst = odb.dbInst_create(block, diode_master, diode_name)
        diode_iterm = diode_inst.findITerm(diode_pin)
        if diode_iterm is None:
            raise click.ClickException(f"{diode_cell} has no {diode_pin} pin")
        x, y = pin_xy(iterm)
        diode_inst.setLocation(x, y)
        diode_inst.setOrient(inst.getOrient())
        diode_inst.setPlacementStatus("PLACED")
        diode_iterm.connect(net)
        inserted += 1

    print(f"Inserted {inserted} targeted diodes; skipped {skipped}.")
    if missing:
        print("Missing targets:", file=sys.stderr)
        for item in missing:
            print(f"  {item}", file=sys.stderr)


@click.command("clone-drivers")
@click.option("--targets", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--prefix", default="TARGETCLONE")
@click_odb
def clone_drivers(reader, targets, prefix):
    block = reader.block
    inserted = 0
    skipped = 0
    missing = []

    for inst_name, pin_name in read_targets(targets):
        sink_inst = block.findInst(inst_name)
        if sink_inst is None:
            missing.append(f"{inst_name}/{pin_name}: missing inst")
            continue
        sink_iterm = sink_inst.findITerm(pin_name)
        if sink_iterm is None:
            missing.append(f"{inst_name}/{pin_name}: missing pin")
            continue
        old_net = sink_iterm.getNet()
        if old_net is None:
            missing.append(f"{inst_name}/{pin_name}: no net")
            continue
        src_iterm = driver_iterm(old_net)
        if src_iterm is None:
            missing.append(f"{inst_name}/{pin_name}: expected exactly one driver on {old_net.getConstName()}")
            continue
        src_inst = src_iterm.getInst()
        src_outputs = output_iterms(src_inst)
        if len(src_outputs) != 1:
            missing.append(f"{inst_name}/{pin_name}: driver {src_inst.getConstName()} has {len(src_outputs)} outputs")
            continue

        clone_name = f"{prefix}_{src_inst.getConstName()}_FOR_{inst_name}_{pin_name}".replace("[", "_").replace("]", "_").replace("/", "_")
        net_name = f"{clone_name}_NET"
        if block.findInst(clone_name) is not None or block.findNet(net_name) is not None:
            skipped += 1
            continue

        clone = odb.dbInst_create(block, src_inst.getMaster(), clone_name)
        x, y = pin_xy(sink_iterm)
        clone.setLocation(x, y)
        clone.setOrient(sink_inst.getOrient())
        clone.setPlacementStatus("PLACED")

        for src_pin in src_inst.getITerms():
            clone_pin = clone.findITerm(src_pin.getMTerm().getConstName())
            if clone_pin is None:
                continue
            if src_pin.getMTerm().getIoType() == "OUTPUT":
                continue
            src_net = src_pin.getNet()
            if src_net is not None:
                clone_pin.connect(src_net)

        new_net = odb.dbNet_create(block, net_name)
        new_net.setSigType(old_net.getSigType())
        clone_out = clone.findITerm(src_iterm.getMTerm().getConstName())
        if clone_out is None:
            missing.append(f"{inst_name}/{pin_name}: clone missing output {src_iterm.getMTerm().getConstName()}")
            continue
        sink_iterm.disconnect()
        clone_out.connect(new_net)
        sink_iterm.connect(new_net)
        inserted += 1

    print(f"Inserted {inserted} targeted driver clones; skipped {skipped}.")
    if missing:
        print("Missing targets:", file=sys.stderr)
        for item in missing:
            print(f"  {item}", file=sys.stderr)


@click.command("split-nets")
@click.option("--targets", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--buffer-cell", default="sky130_fd_sc_hd__buf_4")
@click.option("--buffer-a-pin", default="A")
@click.option("--buffer-x-pin", default="X")
@click.option("--prefix", default="TARGETSPLIT")
@click.option("--fraction-pct", default=10, type=int)
@click.option("--max-targets", default=0, type=int)
@click_odb
def split_nets(reader, targets, buffer_cell, buffer_a_pin, buffer_x_pin, prefix, fraction_pct, max_targets):
    block = reader.block
    buffer_master = block.getDataBase().findMaster(buffer_cell)
    if buffer_master is None:
        raise click.ClickException(f"missing buffer master {buffer_cell}")

    inserted = 0
    skipped = 0
    missing = []
    seen_nets = set()

    for inst_name, pin_name in read_targets(targets):
        if max_targets > 0 and inserted >= max_targets:
            break

        sink_inst = block.findInst(inst_name)
        if sink_inst is None:
            missing.append(f"{inst_name}/{pin_name}: missing inst")
            continue
        sink_iterm = sink_inst.findITerm(pin_name)
        if sink_iterm is None:
            missing.append(f"{inst_name}/{pin_name}: missing pin")
            continue
        old_net = sink_iterm.getNet()
        if old_net is None:
            missing.append(f"{inst_name}/{pin_name}: no net")
            continue
        old_net_name = old_net.getConstName()
        if old_net_name in seen_nets:
            skipped += 1
            continue

        src_iterm = driver_iterm(old_net)
        if src_iterm is None:
            missing.append(f"{inst_name}/{pin_name}: expected exactly one driver on {old_net_name}")
            continue
        src_inst = src_iterm.getInst()
        if src_inst is None:
            missing.append(f"{inst_name}/{pin_name}: driver is not an instance pin on {old_net_name}")
            continue

        driver_x, driver_y = pin_xy(src_iterm)
        sink_x, sink_y = pin_xy(sink_iterm)
        buffer_x = driver_x + ((sink_x - driver_x) * fraction_pct) // 100
        buffer_y = driver_y + ((sink_y - driver_y) * fraction_pct) // 100
        if buffer_x == driver_x and buffer_y == driver_y:
            buffer_x += 920

        base = safe_odb_name(f"{prefix}_{inst_name}_{pin_name}")
        split_inst_name = base
        while block.findInst(split_inst_name) is not None:
            split_inst_name = f"{split_inst_name}_x"
        split_net_name = f"{base}_NET"
        while block.findNet(split_net_name) is not None:
            split_net_name = f"{split_net_name}_x"

        split_inst = odb.dbInst_create(block, buffer_master, split_inst_name)
        a_iterm = split_inst.findITerm(buffer_a_pin)
        x_iterm = split_inst.findITerm(buffer_x_pin)
        if a_iterm is None or x_iterm is None:
            raise click.ClickException(f"{buffer_cell} missing {buffer_a_pin}/{buffer_x_pin}")

        split_net = odb.dbNet_create(block, split_net_name)
        split_net.setSigType(old_net.getSigType())
        a_iterm.connect(old_net)
        x_iterm.connect(split_net)
        sink_iterm.disconnect()
        sink_iterm.connect(split_net)

        split_inst.setLocation(buffer_x, buffer_y)
        split_inst.setOrient(src_inst.getOrient())
        split_inst.setPlacementStatus("PLACED")
        inserted += 1
        seen_nets.add(old_net_name)
        print(f"Split {old_net_name} for {inst_name}/{pin_name} with {split_inst_name}.")

    print(f"Inserted {inserted} net split buffers; skipped {skipped}.")
    if missing:
        print("Missing targets:", file=sys.stderr)
        for item in missing:
            print(f"  {item}", file=sys.stderr)


if __name__ == "__main__":
    cli.add_command(place)
    cli.add_command(clone_drivers)
    cli.add_command(split_nets)
    cli()
