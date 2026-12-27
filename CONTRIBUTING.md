---
---

# Contributing

Open a pull request for changes to the course. Describe what you changed and what you ran. For a lesson correction, name the lesson and include the command or example you verified.

For engine or benchmark changes, include your Mac model, the workload, weight format, and before-and-after results. Keep historical runs and add new measurements to the corresponding file in `results/`.

Follow the [README setup](README.md#set-up) on an Apple silicon Mac and run `uv run pytest`. If you change a diagram, regenerate the SVGs with `uv run -m diagrams.draw` and include them in the pull request.

Use synthetic prompts in shared logs and keep local drafts, downloaded models, and credentials out of commits. For confidential reports, see the [security policy](SECURITY.md).
