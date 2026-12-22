# RefBake

[English](README.md) | 简体中文 | [在线交互画廊](https://nanhudev.github.io/refbake/)

[![RefBake 对比预览](docs/reveal.webp)](https://nanhudev.github.io/refbake/)

单图三维重建常让罗盘表盘糊得无法辨读，也让匣盒上的纹饰发白失真。把照片直接投射到网格上能拉清正面，一转到背面查看便会拖影串色。

RefBake 将参考照片对齐到静态 GLB 网格，收紧轮廓剪影，并仅把纹理细节烘焙到相机可见表面，被遮挡区域维持网格原有着色。可在[在线交互画廊](https://nanhudev.github.io/refbake/)浏览预生成案例。该公开页面仅为静态样本查看器，不提供上传处理，也不运行在线推理。

根据[评测报告](docs/evaluation.md)，RefBake 在 5 个合成模型与 7 个未见偏航角上的平均 8-bit RGB MAE 从 40.46 降至 34.17，在 3 件博物馆藏品的 4 组未标定实拍照片对上平均 MAE 从 48.31 变为 48.12 且整体基本持平（2 组改善、2 组变差）。

## 快速开始

需要 Python 3.11 或更高版本。下方命令在全新克隆后创建 Python 3.12 虚拟环境，安装本地 Studio 界面并启动服务。

```bash
git clone https://github.com/nanhudev/refbake.git
cd refbake
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[studio]"
refbake studio
```

Studio 默认监听 `http://127.0.0.1:7861/`（可用 `--port` 修改端口）。网页界面不提供手动姿态调整控件。如需显式指定相机角度，请在命令行使用 `--pose YAW PITCH ROLL PERSPECTIVE`。

如需直接用内置样本跑一次命令行流程，并将完整对比套件写入新建目录 `demo-result`，可运行以下命令。

```bash
refbake build refbake/studio/samples/painted/reference.png --mesh refbake/studio/samples/painted/input.glb --view front --compare -o demo-result
```

`refbake/studio/samples/painted/reference.png` 本身是经过预处理的预览图，实际效果会随照片、网格与光照条件变化。`-o` 指定的输出目录必须尚不存在或为空目录。仅使用命令行时，运行 `pip install -e .` 即可安装核心依赖。

## 工作原理

自带 GLB 模式（`refbake build <photo> --mesh <model.glb> -o <dir>`）是独立于神经网络推理的几何与图像处理算法，无需安装 PyTorch，也无需下载模型权重。

1. **前景抠图**支持 PNG、JPEG、WEBP 以及安装 `studio` 扩展后的 HEIF 图像。传入 `--alpha` 时优先采用外部遮罩，其次是 `--mask full`，再次是输入图自带的 PNG Alpha 通道。对于不含透明通道的照片，默认的 `--mask auto` 会优先调用在 macOS 14 及以上系统通过 `refbake setup --vision` 编译的可选 Apple Vision 辅助工具，其余情况自动回退到基于 LAB 边缘对比度的简单边界遮罩（`--mask border` 直接采用边界遮罩）。
2. **相机配准**对偏航、俯仰、滚转与透视执行带种子的视角搜索。传入 `--view front` 会以正面先验初始化搜索，同时继续优化各姿态参数。传入 `--view auto` 扩大搜索范围，命令行传入 `--pose YAW PITCH ROLL PERSPECTIVE` 可直接设定相机姿态。
3. **轮廓细化**在 320x320 分辨率下计算多尺度法向感知轮廓对应关系，施加有界、平滑且保持深度的屏幕空间位移。背向顶点位移会衰减，局部梯度受上限约束以防翻转，且仅在遮罩 IoU 提高时接受步进（`--shape` 在 `0` 到 `1` 之间调节形变幅度）。 保守的几何保护机制会在位移引发三角面折叠或新增严格自交时自动缩减顶点位移，在 6 个验证对象上将新增严格相交保持为 0（其中 compass 原始网格已有 3 处既有相交），且该保护不对原始网格修复或水密性作出保证。
4. **表面空间烘焙**用 `xatlas` 重新展开 UV 图集，结合带坡度容差的深度缓冲判定每个纹素的可见性，并将照片的高低频分解混合到朝向相机的表面。低频成分在掠射角更早衰减，正面区域的细微刻画得以保留，被遮挡及背面纹素维持原始网格着色（`--detail` 在 `0` 到 `1` 之间调节烘焙权重，`--size` 可选 `512`、`768`、`1024`、`1536` 或 `2048`，默认 `1024`）。

## 输出套件与输入视角指标

每次 `refbake build` 都会输出 `refined.glb`、抠图预览 `reference.png` 以及 `report.json`。加上 `--compare` 后会写出完整对比套件，方便在 Studio 或其他 GLB 查看器中对照各阶段结果。

- `refined.glb` 保存轮廓对齐后的网格及可见性门控烘焙漫反射贴图。
- `naive.glb` 在同一网格、同一 UV 图集与同一相机下直接投射照片，不加可见性判断或掠射角衰减。
- `coverage.glb` 以灰度图显示各纹素的照片迁移权重分布。
- `base.glb` 将原始网格着色重新烘焙到新 UV 图集上，不混入照片纹理。
- `input.glb` 保留原始输入的自带网格或生成网格。
- `input.jpg` 与 `refined.jpg` 记录配准相机视角下的 512x512 预览图。
- `report.json` 记录相机参数、轮廓细化统计、覆盖率、各阶段耗时及输入视角指标。

校验阶段会重新读取 `refined.glb`，确认三角面数量与内嵌贴图有效，并在估计相机视角下以 512x512 分辨率渲染 `input` 与 `refined`，计算 `source_iou`（前景遮罩 IoU）和 `source_mae_8bit`（前景遮罩内的 8 位 RGB 平均绝对误差）。这两项数值仅作为输入视角对齐的测量代理指标。单张照片只观测到物体的一面，输入视角指标无法衡量或保证新视角下的几何与纹理准确度。评测方法与记录详见 [docs/evaluation.md](docs/evaluation.md)。

## 可选单图模式与 Apple Vision 抠图

省略 `--mesh` 时，RefBake 可先调用 [TripoSR](https://github.com/VAST-AI-Research/TripoSR) 从单张照片生成初始网格，再衔接相同的配准与烘焙流程。该可选模式需要 `git`、`photo` 扩展以及约 1.7 GB 的额外下载内容，由 `refbake setup --weights` 拉取并经 SHA-256 校验后缓存在 `~/.cache/refbake`（可通过 `REFBAKE_HOME` 修改目录）。

```bash
pip install -e ".[studio,photo]"
refbake setup --weights
refbake build path/to/photo.png --compare -o photo-result
```

单图模式自动启用正面视角先验，并可通过 `--faces` 控制初始三角面预算（默认 `18000`）。本仓库中的 TripoSR 推理已在 Apple M5 上测试。

在装有 Xcode 命令行工具（`swiftc`）的 macOS 14 及以上系统，可选编译本地 Apple Vision 前景抠图工具。

```bash
refbake setup --vision
```

未编译该工具且照片不含透明通道时，流程自动回退到内置的边界对比度遮罩。

## 支持格式与限制

- **输入网格**支持静态、自包含、三角化的 `.glb` 文件，需带有内嵌漫反射贴图或顶点颜色。不支持骨骼绑定、动画、Draco 压缩以及 PBR 材质贴图。
- **输出网格**会展平为静态 `.glb`，生成新的 UV 布局并内嵌单张漫反射 PNG 贴图。烘焙结果受输入照片光照影响，不对材质还原度作任何保证。
- **输入照片**支持 PNG、JPEG、WEBP，以及安装 `studio` 扩展后的 HEIF，单文件上限 28 MB、像素上限 3200 万，长边超过 2600 像素时自动缩放。
- **姿态控制**仅在命令行通过 `--pose YAW PITCH ROLL PERSPECTIVE` 提供。Studio 网页界面不包含手动姿态控件。
- **单视角边界**决定了单张照片可恢复的信息范围。轮廓位移上限为画幅尺寸的 6.5%，初始遮罩 IoU 不高于 0.49 时跳过形变，被遮挡区域保留底模原色。单张照片无法为未见侧面或新视角提供准确度保证。

## 开发与前端构建

预构建的前端静态资源位于 `refbake/studio`。如需在本地重新构建界面资源，运行下方命令。

```bash
npm ci && npm run build
```

如需运行 Python 测试套件，安装测试扩展后执行 pytest。

```bash
pip install -e ".[test]"
pytest
```

## 致谢与许可

- 可选单图重建调用 [TripoSR](https://github.com/VAST-AI-Research/TripoSR)（权重托管于 [stabilityai/TripoSR](https://huggingface.co/stabilityai/TripoSR)），由 `refbake setup --weights` 按需下载，未随本仓库分发。
- 样本照片、样本网格及第三方素材来源见 [docs/sources.md](docs/sources.md)。
- 评测方法与输入视角实测数据见 [docs/evaluation.md](docs/evaluation.md)。
- 本仓库原创代码采用 MIT 许可证。附带的第三方样本素材遵循 [docs/sources.md](docs/sources.md) 中列明的各自许可与来源声明，按需下载的 TripoSR 等外部组件遵循其各自上游许可证。
