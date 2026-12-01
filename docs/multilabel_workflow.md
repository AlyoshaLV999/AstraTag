# 多标签图库与训练操作

本文介绍桌面图库的打标、训练以及 Input → Output → 归档流程。下一版自动打标模型的实现和评测见[实施清单](character-tagging/plan.md)。

Windows 命令在仓库根目录执行，沿用项目已有的 Python 和 CUDA 环境。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py astratag_gui.py
```

桌面端和 CLI 默认优先使用项目内已建立的 `datasets/library`。它包含 SQLite 和托管图像。原地登记的原图继续从源目录读取，同一文件 SHA-256 关联多个位置和多个标签。项目内还没有图库时，Windows 使用 `%LOCALAPPDATA%/AstraTag/library`。设置 `ASTRATAG_LIBRARY` 环境变量或传 `--library PATH` 可覆盖默认位置。`--library` 写在子命令前。

新环境可用 `uv sync --extra gui --extra training --extra dev` 安装依赖。只用桌面标注时安装 `gui` extra 即可。真实 CUDA 训练需沿用或另外配置与显卡驱动匹配的 Torch。

## 已打标图片与训练

在「训练与推理 → 训练」选中人物分组，例如 `band`，点「检查训练样本」。图库里保存的手工标签、从源库继承的人物标签，以及在 Output 归档时保留的模型标签都可作为训练数据。日常打标保存后即可检查计数。待打标图片和仍待确认的模型预测不会凭空产生人物正例。

检查报告按人物列出训练和验证中的正、负作品组数。以同组的爱音、素世为例，一张只标了爱音的完整标注图能教模型区分两人，一张标了两人的图则给两人各提供一个正例。两人的同底图差分应放入同一作品组。需运行小规模对照时选「用已打标图片试训」，正式更新用「更新统一模型」。训练和验证都具备正负例才足以试训某个人物。独立作品上的实际漏标和误标仍需另行测量。[验收协议](character-tagging/evaluation.md)

命令行同样可以指定分组或人物。这里的两个 ID 属于当前图库，其他图库请使用自己的 ID。

```powershell
& $py -m astratag.cli.multilabel review-status --namespace band
$trial = Join-Path 'logs/multilabel-runs' ('band-pilot-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $py -m astratag.cli.multilabel trial-train --namespace band --tag-id 1 --tag-id 2 --run-dir $trial --input-size 384 --batch-size 8 --epochs 5 --device auto
```

检查与试训会继承旧划分清单和同一图库的历史快照。相互矛盾的历史划分会隔离整个作品组。桌面试训结果保存在 `logs/character-trials/<图库ID>/<运行ID>/`。这个位置和命令行示例使用的 `logs/multilabel-runs/` 都会被自动发现。使用其他目录时，下一次检查和试训可传 `--previous <上一次试训目录>/snapshot.json`。

## 原图登记与桌面操作

Windows 用户可在资源管理器中双击项目根目录的 `Start-AstraTag.cmd` 启动桌面版。若从管理员 PyCharm 或管理员终端启动，Windows 会阻止普通资源管理器向该窗口拖入文件。使用普通权限启动即可。

在「手动分类归档」中，可从 Windows 资源管理器把一张或多张图片、目录，或两者一起拖到图片区。空图库和缩略图区域都支持拖入。目录会递归导入，标签沿用松手时选中的图库筛选标签。与「导入图片」「导入目录」相同，带标签重复导入会将已有图片的正标签替换为本次所选标签。

图库「筛选」模式中，单击人物标签只显示唯一标签为该人物的图片。双击标签可查看含有该人物的图片，继续双击其他人物可追加筛选条件。「同时包含」取交集，「包含任意」取并集。Ctrl+Tab 和 Ctrl+Shift+Tab 切换到相邻人物时会使用唯一标签筛选。

原图可以留在现有目录。登记时读取文件 SHA-256，并按已配置的映射继承源库人物标签。同一文件可关联多个路径。只有目录名而没有人物映射的图仍待打标。映射格式可参考 [originals.example.json](../configs/legacy_label_maps/originals.example.json)。

```powershell
& $py -m astratag.cli.workflow index-originals --directory '<原图数据集目录>' --mapping configs/legacy_label_maps/originals.example.json
```

1. 将待处理文件放在项目 `input/`（或在「设置与日志」中自定义的 Input 目录），到「训练与推理 → 推理」选模型，点「推理 Input」。成功处理的图片进入 Output，含通过阈值的人物标签或等待手动补标。原文件留在 Input 直到归档成功。
2. 在「手动分类归档 → 筛选 → 来源」选择 **Output**。核对结果，在「打标」中追加、替换或移除人物标签。没有在册人物的图可标为 `OUTOFTAG`。清空所有人物后，图片仍留在 Output 等待补标。
3. 选中图片后可在右侧双击「SFW」或「NSFW」，批量应用到所选图片。分级默认是 SFW，已有 NSFW 标注继续保留。
4. 归档时，选中的图片或当前筛选结果中带标签的图片会按保留的标签分组写到「设置与日志」配置的归档目录 `<归档目录>/<标签分组>/`（未配置时优先使用已登记原图目录，否则默认为工作区 `datasets/archived/`）；`OUTOFTAG` 默认写到工作区 `datasets/OUTOFTAG/`（也可在「设置与日志」修改）。跨组人物图使用标签最多的组，并列时按内容哈希固定选择一个，图库保留所有人物标签。文件校验通过后清理 Input 中字节相同的原文件。没有标签的图片留在 Output。
5. 在「训练与推理 → 生成缓存」可按单个数据分组和分辨率预先生成缓存；开始训练时也会自动在缓存目录（默认 `cache/multilabel/`，可在「设置与日志」修改）中复用已有缓存并为无缓存的训练图片建立缓存。生成缓存和训练读取原图时优先使用图库登记的原始路径。同一图片被多个分组查询到时仍只需要一份对应分辨率的缓存。
6. 在「训练」选「更新统一模型」，点亮本轮要训练的标签分组，可多选或点「全选」。默认 384 px、20 轮、批量 8。首次成功训练后建立该图库的统一模型。以后选一两个分组即可添加或更新，沿用已有主干、分辨率和历史划分。推理一直选择「统一模型（当前版本）」。

人物模型使用已有标注训练，模型刚写入 Output 的标签留待人工核对。验证集 AP 衡量排序表现，Input 中人物集合的完整性和准确性用独立作品检验。

## 分批训练与效果判断

- 冻结的 DINOv3 主干为所有标签提取同一种特征，每个标签有独立的线性输出和 sigmoid。一次推理只加载一个模型，各标签可同时命中。未选标签的权重、偏置和阈值原样保留。若启用补充候选，新加入的标签可能改变有限候选名额的排序。
- 选中已训练过的分组时，本轮用该分组所有可用的历史和新增已确认标注。逐标签比较训练、验证和校准证据，相同证据会跳过。新增大量差分图仍可能过拟合。把同底图放在同一作品组，并给独立作品补充已确认的正例、易混负例和校准样本。训练按验证 Macro AP 选取轮次，分数相同时优先使用验证损失更低的一轮。
- 标签在训练和验证中都需要已知正负例才参与更新。对已有标签，将候选和上一版放在同一验证面板上比较。AP 下降、AP 持平而验证损失上升、原有自动打标阈值无法通过校准，或验证面板上的自动打标精确率或召回下降时，保留上一版权重和阈值。新标签在校准不足时可供人工候选。固定面板经过多次用来选模后，仍需用独立复核样本确认真实漏标与误标。
- 每轮在 `logs/multilabel-runs/` 保存快照和报告。查看 `report.json` 的 `update_outcomes` 可区分新增、更新、证据未变、证据不足和触发回退条件的标签。`previous_validation_ap` 可与 `validation.per_tag` 对照，查看本轮有资格重训的旧标签在同一面板上的 AP。统一模型只有在有效更新后才推进到新版本，历史版本仍可单独推理。首轮可选「从已有模型接入」，继承一个兼容的已注册多标签模型。多个历史模型原来分别训练的分组，可以在统一模型中逐个重训。独立训练仍可用于对照。

```powershell
& $py -m astratag.cli.workflow train --group band --device cuda
& $py -m astratag.cli.workflow train --group gi --device cuda
& $py -m astratag.cli.workflow predict --device cuda
```

命令行首次接入旧模型可加 `--from-model <已注册版本ID>`。若要生成独立版本，加 `--standalone`。推理也可通过 `--model <已注册版本ID>` 指定历史版本。

## 旧缓存迁移与调试命令

1. 生成预演并打开 JSON 的 `summary` 和 `problems`。预演读取原图、缓存索引、缓存文件和选定的旧输入、输出目录。它统计文件的实际 SHA-256、每个目录的来源数、跨目录重复、缺失文件和最大新增存储量。

   ```powershell
   & $py -m astratag.cli.library migrate-preview --dataset band --include-output --output logs/multilabel/band-preview.json
   ```

2. 将预演导入独立试点图库。源文件保留在原目录。命令可重跑，已确认标注和已有状态会被保留。报告已有文件名时，请指定新的报告文件路径。

   ```powershell
   & $py -m astratag.cli.library migrate-apply --preview logs/multilabel/band-preview.json --report logs/multilabel/band-import.json
   ```

   老目录名会显示在导入来源中。对已经人工确认过的目录，可以给上述命令加 `--confirmed-map PATH`，批量登记已知正例（格式模板见 [originals.example.json](../configs/legacy_label_maps/originals.example.json)）。映射是 JSON 数组，下面只是格式示例。

   ```json
   [
     {
       "dataset": "example",
       "folder": "reviewed_folder",
       "tags": [
         {"kind": "character", "namespace": "example", "name": "角色 A"},
         {"kind": "character", "namespace": "example", "name": "角色 B"}
       ]
     }
   ]
   ```

   该映射只对旧数据集和缓存生效。未列出的标签仍是未知，原有人工正负标注优先。旧 `output/OUTOFTAG` 进入待复核。缓存文件单独校验实际字节，并记录旧索引中的原图哈希。裁剪、重编码和差分图保留独立对象。

3. 在桌面端补标，并检查图库完整性。可按归档状态导出文件与 `labels.json`。

   ```powershell
   & $py -m astratag.cli.library check
   & $py -m astratag.cli.library backup '<path/to/backups/astratag-pilot>'
   & $py -m astratag.cli.library export '<path/to/exports/astratag-pilot>' --state archived
   ```

   备份目标须是新目录。备份包含图库 SQLite 和引用的图像对象，训练快照和运行目录按需另备份。用同一 `--library` 参数指向备份目录可以检查恢复结果。若输出目录已存在，换一个新目录再执行。

## 标注和快照

- 在图库或 Output 双击图片，可添加多个角色，并单独填写 SFW、NSFW 或未知。图库里保存的标注可直接训练。
- Output 归档会确认该图保留的推理标签。已标为未出现的角色仍保留其判断。
- 同底图的表情或戒指差分可批量设置同一作品组，并分别写标签。跨划分的历史作品组会被隔离，配置和旧清单保留。用上版快照作为下一版的 `--previous` 可锁定已有分配。
- 阈值评估需要足够多的独立作品组。试点优先给多人图、易混角色、无目标角色图和独立来源补标。

```powershell
& $py -m astratag.cli.multilabel snapshot --namespace band --output logs/multilabel/band-v1.json
```

这一步只读取数据库、已有日志清单和显式提供的历史快照。输出的摘要包含固定标签顺序、各划分中每个标签的正例、负例和未知证据。训练会检查至少一个角色标签在训练、验证中都有已确认的正例和负例。存在校准证据不足的标签时，它们可保留人工标注。

## 开始真实训练前

上面的导入、标注和快照步骤都可以在训练前完成。下面的 `train` 命令才会加载 DINOv3 并使用 GPU。默认只使用现有权重缓存。首次缺少权重时，需要先取得模型访问权限，再自行在命令中加 `--allow-download`。关闭占用显存的程序后再启动。

```powershell
& $py -m astratag.cli.multilabel train --snapshot logs/multilabel/band-v1.json --run-dir logs/multilabel/band-baseline-v1 --device cuda
```

运行目录生成 `snapshot.json`、`latest.pt`、`best.pt` 和 `report.json`。基线从保留全图长宽比的输入提取冻结的 DINOv3 特征，在已知标签上训练线性分类头，以验证 Macro AP 选模，使用独立校准集确定建议阈值。用同一快照、运行目录和配置加 `--resume` 可恢复。封存测试与生产发布另行安排。

首轮试用可显式用本次候选生成建议，先限制在几张待复核图片。桌面端点刷新后可接受或驳回建议。接受才会更新标注。

```powershell
& $py -m astratag.cli.multilabel predict --checkpoint logs/multilabel/band-baseline-v1/best.pt --state review --limit 10
```

## 回归验收

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:QT_QPA_PLATFORM = 'offscreen'
uv run --no-sync pytest -q
```

验收覆盖字节去重、差分保留、跨目录迁移、无原图缓存来源、完整复核与未知掩码、批量撤销、备份恢复、作品组划分、训练恢复和预测建议。CLI 端到端测试在 CPU 上运行本地随机初始化的微型 DINOv3 和合成图。
