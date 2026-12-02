"""Save and resume the double-well experiments without mixing different runs.

Checkpoints contain complete batches of paths, or one complete timing
replicate. A temporary file becomes a checkpoint only after it is fully
written. An interrupted batch is repeated from its original per-path seeds.
Only the Python standard library is used.
"""

import csv
import hashlib
import json
import os
from pathlib import Path
import platform


DATA_DIRECTORY = "DoubleWell_Vanilla_v1"
IMPLEMENTATION = "algorithm01_vanilla_icb_reversal_v1"


def positive_integer(value, name):
    """Require an actual positive integer, not True or a rounded float."""
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def implementation_metadata():
    """Identify the sampler sources and the environment used for a run."""
    functions = Path(__file__).resolve().parents[2] / "functions"
    fingerprint = hashlib.sha256()
    for filename in sorted(functions.glob("*.py")):
        fingerprint.update(filename.name.encode("utf-8"))
        fingerprint.update(filename.read_bytes())
    return {
        "implementation": IMPLEMENTATION,
        "sampler_fingerprint": fingerprint.hexdigest(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


def write_json(filename, value):
    """Replace a JSON file only after its complete replacement is on disk."""
    temporary = filename.with_suffix(filename.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as output:
        json.dump(value, output, allow_nan=False)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, filename)


def write_csv(filename, rows):
    """Write complete CSV rows without exposing a half-written final file."""
    if not rows:
        raise ValueError(f"{filename.name}: no rows to save")
    temporary = filename.with_suffix(".csv.tmp")
    with open(temporary, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, filename)
    print("Saved:", filename, flush=True)


def save_status(folder, phase, config, target, completed, complete=False):
    """Mark final exports complete only after every requested item is saved."""
    positive_integer(target, "target")
    if type(completed) is not int or not 0 <= completed <= target:
        raise ValueError("Invalid completed count")
    if complete and completed != target:
        raise ValueError("Cannot mark an unfinished experiment complete")
    write_json(folder / f"{phase}_status.json", {
        "phase": phase, "config": config, "target": target,
        "completed": completed, "complete": complete,
    })


def begin_phase(folder, phase, config, target):
    """Check an existing run before changing its completion record."""
    filename = folder / f"{phase}_status.json"
    completed = 0
    if filename.exists():
        with open(filename, encoding="utf-8") as source:
            old = json.load(source)
        if not isinstance(old, dict) or old.get("config") != config:
            raise ValueError(
                f"{phase}: saved settings or sampler code differ. Restore the "
                "original configuration, or use a separate data directory."
            )
        completed = old["completed"]
        if completed > target:
            raise ValueError(f"{phase}: cannot shrink below the saved item count")
    save_status(folder, phase, config, target, completed)


def read_complete_status(folder, phase):
    """Read-only check used by the plotting and table scripts."""
    filename = folder / f"{phase}_status.json"
    with open(filename, encoding="utf-8") as source:
        status = json.load(source)
    if (not isinstance(status, dict) or status.get("phase") != phase
            or status.get("complete") is not True):
        raise ValueError(f"{phase}: finish the simulations and exports first")
    positive_integer(status.get("target"), "target")
    positive_integer(status.get("completed"), "completed")
    if status["target"] != status["completed"]:
        raise ValueError(f"{phase}: requested and completed counts do not match")
    config = status.get("config")
    if not isinstance(config, dict) or config.get("implementation") != IMPLEMENTATION:
        raise ValueError(f"{phase}: unexpected sampler implementation")
    fingerprint = config.get("sampler_fingerprint", "")
    if (not isinstance(fingerprint, str) or len(fingerprint) != 64
            or any(letter not in "0123456789abcdef" for letter in fingerprint)):
        raise ValueError(f"{phase}: missing or invalid source fingerprint")
    for name in ["python_version", "platform"]:
        if not isinstance(config.get(name), str) or not config[name]:
            raise ValueError(f"{phase}: missing {name}")
    return status


def read_checkpoints(folder, config, target, validate_item):
    """Load consecutive batches, validating their settings and saved items."""
    items = []
    filenames = list(folder.glob("batch_*.json"))
    try:
        filenames.sort(key=lambda filename: int(filename.stem.split("_")[1]))
        for batch, filename in enumerate(filenames, start=1):
            if filename.name != f"batch_{batch:05d}.json":
                raise ValueError("Checkpoint batch numbers must be consecutive")
            with open(filename, encoding="utf-8") as source:
                saved = json.load(source)
            if saved["config"] != config:
                raise ValueError(f"{filename}: checkpoint configuration does not match")
            records = saved["items"]
            if not isinstance(records, list) or not records:
                raise ValueError(f"{filename}: empty or malformed checkpoint")
            if saved["first"] != len(items) + 1 or saved["last"] != len(items) + len(records):
                raise ValueError(f"{filename}: checkpoint item numbers have a gap")
            for record in records:
                number = len(items) + 1
                if record["number"] != number or number > target:
                    raise ValueError(f"{filename}: invalid item number or smaller target")
                validate_item(number, record["result"])
                items.append(record["result"])
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError(f"Malformed checkpoint in {folder}") from error
    return items, len(filenames)


def run_checkpointed(folder, name, config, target, batch_size, make_item,
                     validate_item, on_checkpoint=None):
    """Reuse saved items, then produce and save only the missing ones.

    make_item(number) handles its own deterministic seed. No random numbers
    are drawn by this bookkeeping code. Each result can be a list of path
    records or a dictionary containing a whole timing replicate.
    """
    positive_integer(target, "target")
    positive_integer(batch_size, "batch_size")
    checkpoint_folder = folder / "checkpoints" / name
    checkpoint_folder.mkdir(parents=True, exist_ok=True)
    items, batch = read_checkpoints(checkpoint_folder, config, target, validate_item)
    print(f"[{name}] Reusing {len(items)}/{target} saved items.", flush=True)

    while len(items) < target:
        first = len(items) + 1
        last = min(target, first + batch_size - 1)
        current = []
        for number in range(first, last + 1):
            result = make_item(number)
            validate_item(number, result)
            current.append({"number": number, "result": result})
        batch += 1
        write_json(checkpoint_folder / f"batch_{batch:05d}.json", {
            "config": config, "first": first, "last": last, "items": current,
        })
        items.extend(record["result"] for record in current)
        print(f"[{name}] Checkpoint saved through item {last}/{target}.", flush=True)
        if on_checkpoint is not None:
            on_checkpoint(last)
    return items
