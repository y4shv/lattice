---
name: check-resources
description: Detect the CPU, memory, disk and GPU available before planning, writing or running ML code. Use at the start of any code planning, writing or execution task so jobs fit the machine.
---

# Check resources

Run before designing or launching anything heavy:

```bash
.venv/bin/python .claude/skills/check-resources/scripts/resources.py
```

The script prints JSON with CPU cores, total and free RAM, free disk space, and the accelerator (CUDA, Apple MPS or none).

Use the result to:
- Pick batch sizes and worker counts that fit in free RAM and VRAM.
- Choose the device in code: `cuda` if available, else `mps`, else `cpu`.
- Decide whether a job needs remote compute. If a run would take over ~30 minutes on this machine, say so in your answer and suggest a smaller proxy run first.
- Record the numbers in the notes file of your task so later experts do not guess.
