<div align="center">

# CNLL: A Semi-Supervised Approach for Continual Noisy Label Learning

**Nazmul Karim, Umar Khalid, Ashkan Esmaeili, Nazanin Rahnavard**

[![CVPRW 2022](https://img.shields.io/badge/CVPR%20Workshops-2022%20(CLVision)-1f6feb.svg)](https://openaccess.thecvf.com/content/CVPR2022W/CLVision/html/Karim_CNLL_A_Semi-Supervised_Approach_for_Continual_Noisy_Label_Learning_CVPRW_2022_paper.html)
[![arXiv](https://img.shields.io/badge/arXiv-2204.09881-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2204.09881)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Paper (CVF)](https://openaccess.thecvf.com/content/CVPR2022W/CLVision/papers/Karim_CNLL_A_Semi-Supervised_Approach_for_Continual_Noisy_Label_Learning_CVPRW_2022_paper.pdf) ·
[arXiv](https://arxiv.org/abs/2204.09881) ·
[Citation](#citation)

</div>

## TL;DR

In continual learning, new tasks arrive as a data stream. In practice their labels are also noisy, which makes catastrophic forgetting worse. **CNLL** purifies the stream cheaply. A small delay buffer is warmed up with cross-entropy, and each sample's class-masked MSE loss is compared against a parameter-free threshold (the mean loss) to split the buffer into clean and noisy parts. Small replay buffers keep the most confident clean samples and the highest-loss noisy samples. The model is then fine-tuned semi-supervised, with the clean data as labeled and the noisy data as unlabeled, so every sample contributes. The fine-tuning uses label refinement, Mix-up and a uniform-prior regulariser. CNLL beats the previous state of the art (SPR) on MNIST, CIFAR-10 and CIFAR-100, for example by 24.8 points on CIFAR-10 with 20% symmetric noise.

## Method

<p align="center">
  <img src="docs/assets/cnll_overview.svg" alt="CNLL overview: delay buffer, loss-based purification into clean and noisy buffers with replay, then semi-supervised fine-tuning" width="900">
</p>

See Sec. 4 and Algorithms 1–2 of the paper. The original algorithm figure is in [`resources/algorithm.png`](resources/algorithm.png).

## Results

Numbers are copied from the paper (arXiv:2204.09881). Each is the average of five runs with different random seeds, and the delay buffer size is 500. SPR is the previous state of the art. The paper also lists all the other baselines.

**MNIST and CIFAR-10** (overall accuracy % after continual learning over all tasks, Table 1)

| Method | MNIST sym 20 | sym 40 | sym 60 | asym 20 | asym 40 | CIFAR-10 sym 20 | sym 40 | sym 60 | asym 20 | asym 40 |
|---|---|---|---|---|---|---|---|---|---|---|
| SPR | 85.4 | 86.7 | 84.8 | 86.8 | 86.0 | 43.9 | 43.0 | 40.0 | 44.5 | 43.9 |
| **CNLL** | **92.8** | **90.1** | **88.8** | **91.5** | **89.4** | **68.7** | **65.1** | **52.8** | **67.2** | **59.3** |

**CIFAR-100** (accuracy %, Table 2)

| Method | random sym 20 | 40 | 60 | superclass sym 20 | 40 | 60 |
|---|---|---|---|---|---|---|
| SPR | 21.5 | 21.1 | 18.1 | 20.5 | 19.8 | 16.5 |
| **CNLL** | **38.7** | **32.1** | **26.2** | **39.0** | **32.6** | **27.5** |

## Installation

These are the instructions that come with the code. They were not re-tested for this README update.

```bash
conda create --name CNLL python=3.6
conda activate CNLL
pip install torch==1.7.0 torchvision==0.8.1
pip install -r requirements.txt
```

[`requirements.txt`](requirements.txt) pins `torch==1.7.0`, `torchvision==0.8.1`, `kornia==0.4.1` and `Pillow==9.0.1`, plus numpy, PyYAML, scipy, six, tensorboardX, networkx, tqdm, colorful and colorlog. Requirements: Python >= 3.6.1 and a CUDA-capable GPU.

## Data preparation and usage

CNLL runs in two stages.

**1. Build the noisy continual-learning task stream.** `main.py` splits a dataset into class-incremental tasks, corrupts the labels and writes one set of `.npy` files per task into the `data_root` of the chosen config (`./data/CIFAR10/`, `./data/CIFAR100/` or `./data/MNIST/`). Dataset settings are in `configs/*.yaml` and the task splits in `episodes/*.yaml`.

```bash
python main.py --log-dir [log directory path] --c [config file path] --e [episode file path] --override "|" --random_seed [seed]
```

CIFAR-10, 40% asymmetric noise:

```bash
python main.py --log-dir ./data --c configs/cifar10_spr.yaml --e episodes/cifar10-split_epc1_asym_a.yaml --override "asymmetric_noise=True|corruption_percent=0.4"
```

CIFAR-100, 40% superclass symmetric noise (labels are flipped within the 20 superclasses, or randomly with `superclass_noise=False` and `episodes/cifar100rnd-split_epc1_a.yaml`):

```bash
python main.py --log-dir ./data --c configs/cifar100_spr.yaml --e episodes/cifar100sup-split_epc1_a.yaml --override "superclass_noise=True|corruption_percent=0.4"
```

**2. Run CNLL on the generated tasks.** The `.npy` files must be in the folder given by `--data_path` (default `./data/CIFAR10`). The noise mode and rate must match the ones used in step 1.

| Paper table | Setting | Command |
|---|---|---|
| Table 1 | CIFAR-10, 40% asymmetric | `python Train_cifar_CNLL.py --dataset cifar10 --noise_mode asym --r 0.4` |
| Table 2 | CIFAR-100, 40% superclass symmetric | `python Train_cifar_CNLL.py --dataset cifar100 --noise_mode sup --r 0.4` |
| Table 2 | CIFAR-100, 40% random symmetric | `python Train_cifar_CNLL.py --dataset cifar100 --noise_mode rand --r 0.4` |
| Table 1 | MNIST | `Train_mnist_task.py` (same arguments; see Known issues) |

For CIFAR-100, step 1 writes to `./data/CIFAR100/`, so also pass `--data_path ./data/CIFAR100` (the default points to CIFAR-10). Change `--r` / `corruption_percent` for the other noise rates. These commands were not re-run for this README update.

## Pretrained checkpoints

No trained checkpoints have been released for this repository.

## Repository structure

```text
CNLL/
├── main.py, train.py, data.py, utils.py   # stage 1: build the noisy task stream (SPR-style data scheduler)
├── configs/                               # dataset / noise configs (MNIST, CIFAR-10, CIFAR-100)
├── episodes/                              # task splits
├── Train_cifar_CNLL.py                    # stage 2: CNLL purification + SSL fine-tuning (CIFAR)
├── Train_mnist_task.py                    # stage 2 for MNIST
├── dataloader_*.py                        # buffers, separation and fine-tuning loaders
├── PreResNet_multitask.py                 # backbone
├── Contrastive_loss.py, autoaugment.py    # losses and augmentation
├── resources/algorithm.png                # paper figure
└── docs/assets/                           # README diagram
```

## Known issues

These were found by reading the code; they are documented here but the code itself has not been modified.

- `train.py:60-62` saves files named `<dataset>_Train_labels_...` (for MNIST, `mnist_Train_labels_...` in `./data/MNIST/`), but `Train_mnist_task.py:463` loads `MNIST_train_labels_...` from `--data_path` (default `./data/mnist`). The names and folders differ, so on a case-sensitive file system the MNIST files have to be renamed or moved.
- `main.py` defines `--savepath`, but the files are written to the config's `data_root` (`main.py:98`).
- `Train_cifar_CNLL.py:105,108` and `Train_mnist_task.py:103,106` call `iterator.next()`, which fails on PyTorch 2.x (use the pinned PyTorch 1.7.0).
- `--resume` is declared with `type=bool`, so any value given on the command line is read as `True`.

## Citation

```bibtex
@InProceedings{Karim_2022_CVPR,
    author    = {Karim, Nazmul and Khalid, Umar and Esmaeili, Ashkan and Rahnavard, Nazanin},
    title     = {CNLL: A Semi-Supervised Approach for Continual Noisy Label Learning},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
    month     = {June},
    year      = {2022},
    pages     = {3878-3888}
}
```

## Acknowledgements

The task-stream generation and evaluation protocol follow [SPR (Kim et al., ICCV 2021)](https://arxiv.org/abs/2110.07735). The semi-supervised fine-tuning builds on [UNICON](https://github.com/nazmul-karim170/UNICON) and [DivideMix](https://github.com/LiJunnan1992/DivideMix).

## License

Released under the [MIT License](LICENSE).

Questions: nazmul.karim170@gmail.com
