import os
import re

EXPERTS = ["kitchen", "display", "climate"]
BASE_PATH = "models/experts"


def find_latest_ckpt(files):
    pattern = re.compile(r"ckpt-(\d+)\.index")
    steps = []

    for f in files:
        match = pattern.match(f)
        if match:
            steps.append(int(match.group(1)))

    if not steps:
        return None

    return max(steps)


def find_active_ckpt(path):
    checkpoint_path = os.path.join(path, "checkpoint")

    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            match = re.match(r'model_checkpoint_path:\s+"([^"]+)"', line.strip())
            if match:
                return match.group(1)

    return None


def check_expert(expert):
    path = os.path.join(BASE_PATH, expert)

    print(f"\nChecking: {expert}")

    if not os.path.exists(path):
        print("ERROR: Folder missing")
        return

    files = os.listdir(path)

    if "checkpoint" not in files:
        print("ERROR: 'checkpoint' file missing")
        return

    print("OK: checkpoint file exists")

    active = find_active_ckpt(path)
    if active is None:
        print("ERROR: checkpoint file does not name an active checkpoint")
        return

    active_index_file = f"{active}.index"
    active_data_file = f"{active}.data-00000-of-00001"

    if active_index_file in files and active_data_file in files:
        print(f"OK: Active checkpoint: {active}")
    else:
        print(f"ERROR: Active checkpoint files missing for {active}")
        return

    latest = find_latest_ckpt(files)

    if latest is None:
        print("ERROR: No ckpt-* files found")
        return

    print(f"Info: Highest checkpoint files present: ckpt-{latest}")


def main():
    print("=== CHECKING ALL EXPERT CHECKPOINTS ===")

    for expert in EXPERTS:
        check_expert(expert)


if __name__ == "__main__":
    main()
