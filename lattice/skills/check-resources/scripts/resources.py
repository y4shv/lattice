"""Print the machine's compute resources as JSON."""
import json
import os
import platform
import shutil
import subprocess


def total_ram_bytes():
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
        return int(out.stdout.strip())
    except Exception:
        return None


def accelerator():
    info = {"type": "none"}
    try:
        import torch

        if torch.cuda.is_available():
            info = {
                "type": "cuda",
                "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                "vram_bytes": [torch.cuda.get_device_properties(i).total_memory
                               for i in range(torch.cuda.device_count())],
            }
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info = {"type": "mps"}
    except ImportError:
        info["note"] = "torch not installed; accelerator not probed"
    return info


def main():
    disk = shutil.disk_usage(".")
    gb = lambda b: None if b is None else round(b / 1e9, 1)
    print(json.dumps({
        "platform": platform.platform(),
        "cpu_cores": os.cpu_count(),
        "ram_total_gb": gb(total_ram_bytes()),
        "disk_free_gb": gb(disk.free),
        "accelerator": accelerator(),
    }, indent=2))


if __name__ == "__main__":
    main()
