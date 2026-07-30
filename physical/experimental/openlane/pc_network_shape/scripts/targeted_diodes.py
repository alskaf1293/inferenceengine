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
    for inst_name, pin_name in read_targets(targets):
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

        diode_name = f"{prefix}_{inst_name}_{pin_name}".replace("[", "_").replace("]", "_").replace("/", "_")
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


if __name__ == "__main__":
    cli.add_command(place)
    cli.add_command(clone_drivers)
    cli()
