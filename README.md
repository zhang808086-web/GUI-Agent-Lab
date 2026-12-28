# GUI Agent Lab

[English](README.md) · [中文](README.zh-CN.md)

**What changes when a GUI agent learns to imitate its teacher, and how can we test whether those changes help it complete tasks?**

This repository brings together two experiments on MobileWorld. Online distillation tracks how a 2B student learns from a frozen 32B teacher. SAFE-GUI studies how to restore an intermediate state and compare alternative actions after an interaction fails.

## 40-second walkthrough

![A walkthrough of the KL calculation and three offline SAFE-GUI checks](docs/demo/gui-agent-lab-demo.gif)

[Watch the full-size MP4](https://github.com/zhang808086-web/GUI-Agent-Lab/blob/main/docs/demo/gui-agent-lab-demo.mp4)

The walkthrough shows actual command output. It recomputes the reported KL decrease and runs three synthetic SAFE-GUI checks without a model, API key, or connected device.

## Online distillation

The student samples actions from the current screenshot and history. The frozen teacher scores the same sampled tokens, and the update changes the student's language-layer LoRA parameters. The spatial supervision experiments used SAM3 masks. The published [loss implementation](online-distillation/opd_losses.py) and [update step](online-distillation/training_core.py) illustrate parts of the training pipeline.

![Mean action KL per token falls from 2.528 to 1.923 across five checkpoints from step 0 to step 288](docs/figures/control50-action-kl.png)

On eight fixed out-of-training diagnostic states, screenshots, teacher targets, and token prefixes were held constant. Mean action KL per token fell from **2.528 to 1.923** over **288 LoRA updates**, a **23.93%** relative reduction. The [CSV](online-distillation/results/diagnostic_report.csv) contains the reported aggregates. Each plotted marker is one recorded checkpoint.

Task outcomes were measured separately. The archived runs recorded **12 successes on 111 valid evaluations**, with **6 additional attempts missing valid scores**. These are observations across two environments. They do not establish a task-success gain from distillation. [Evaluation breakdown](online-distillation/results/evaluation_report.csv)

## SAFE-GUI failure recovery

An action that fails after an emulator restore can be hard to interpret. SAFE-GUI checks the shared starting state and limits the candidate branch to a fixed decision budget. It allows feedback only when repeated clicks produce the same observed state.

The offline example covers three conditions.

| Input | Result |
| --- | --- |
| Same click twice and the visible state stays unchanged both times | Insert execution feedback into the candidate prompt |
| The screen changes after the second click | Skip repeated-click feedback |
| The intermediate state cannot be restored | Stop before requesting another action |

See the [branch protocol](safe-gui/protocol.py), the [synthetic example](safe-gui/demo.py), and the [feedback tests](safe-gui/test_feedback.py).

## Run locally

From the repository root, use Python 3.10 or newer. These commands use only the standard library.

~~~sh
python online-distillation/metrics.py
python safe-gui/demo.py
python -m unittest discover -s safe-gui
~~~

To run the CPU tensor tests for distillation and redraw the figure from the CSV, install the optional dependencies.

~~~sh
python -m pip install torch matplotlib
python -m unittest discover -s online-distillation
python online-distillation/plot_kl.py
~~~

The public repository contains the offline examples, selected research modules, and report-level measurements. The full training run depends on model weights, emulator snapshots, and the original server environment, which are outside this release.
