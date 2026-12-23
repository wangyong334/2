# sOMS 离线分割试跑（EVIMO 第一版）

无需摄像头、预训练权重或图形界面。sOMS 是固定参数网络，使用训练集只做推理，不更新权重。

## Linux 服务器

```bash
cd /media/stephen/sdb3/home/stephen/wy_data/MOS
conda create -n soms-gpu python=3.10 -y
conda activate soms-gpu
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-evimo.txt
python -m pip install --no-deps sinabs==3.1.3
python run_wall.py
```

单独安装 Sinabs 是为跳过硬件依赖 samna，其他运行依赖由前两次 pip 安装提供。
已安装环境时只需激活后执行最后一行。安装命令参考 [PyTorch 2.6.0](https://pytorch.org/get-started/previous-versions/#v260)。
运行入口按 nvidia-smi 编号选择物理 GPU 1，只读取项目旁的 `../datasets/EV-IMO/train_wall_npz.tar.gz`。
默认跑第一条序列前 10 帧，结果在 `results/train_wall_check/`。运行 `python run_wall.py --full` 跑全部 Wall 训练序列，结果在 `results/train_wall/`。
两者均临时解包到各自结果目录，结束后自动清理临时序列，保留原压缩包。不会读取评测集。
不要使用根目录旧的 requirements.txt 或直接运行 EVIMObenchmark.py；后者依赖作者本地路径与预处理文件。

## 可选：另行评测（与 Wall 训练包分开）

只读取可信来源的 NPZ，因官方 meta 使用 Python pickle。对已经解压的 [EVIMO 官网](https://better-flow.github.io/evimo/download_evimo.html)评测序列，使用单独入口：

```bash
python run_evimo.py data/eval --out results/eval
```

数据来源：Mitrokhin et al., EV-IMO: Motion Segmentation Dataset and Learning Pipeline for Event Cameras, IROS 2019。
原数据未修改，许可为 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，转载须保留署名及许可。

## 如何读结果

- 每条序列输出一张 PNG（从左至右是输入事件、标注内事件、预测前景），以及汇总的 summary.json。
- 以每个标注时间戳为右端点，取前 20 ms 的事件（左闭右开），两种极性合并为二值占用图。原仓库没有提供生成 EVIMObenchmark.py 所需两个 NPY 的完整流程，这是本入口的预处理选择，不是作者已确认的设置。
- 保留原 egomotion 的张量形状、LIF 参数与双线性插值后转布尔的逻辑，默认阈值 0.86。尚未修正时间维度或验证时间常数的物理意义。
- event_miou：每帧在事件活跃像素上，以独立标注为真值计算 IoU，再对并集非空的帧取平均；不筛选背景比例。不等于稠密物体轮廓 IoU。
- legacy_precision：复用原脚本背景/前景事件像素比小于 2 的条件，在有预测的入选帧上计算平均查准率。legacy_selected 是入选帧数，legacy_nonempty_predictions 是实际计分帧数；无有效帧时为 null。此项不是标准 IoU。
- 这里只验证了读数据、推理和评测流程，不表示已复现论文分数。各次运行请使用不同的 --out 以保留结果。
