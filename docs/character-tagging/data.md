# 数据盘点与人物标注手册

先从三个来源各抽一批独立作品，人工写出每张图里的全部已知角色。有了这批参照图，才能判断一次换模型究竟减少了串认，还是只减少了出标签的次数。全量原图可以留在原盘。

## 1. 可复核的本地盘点

2026-11-19 递归枚举指定目录，以文件为单位，包含普通子目录，跳过 Windows 重解析点。三个根均完成枚举。按当前 `image_files.ALLOWED_SUFFIXES` 统计 JPG、JPEG、PNG、WebP、HEIC，大小写等价。下表仅使用路径、扩展名与文件长度。视频和 GIF 计入“所有文件”。重编码、重复下载、损坏图片和同作品多版本的实际数量，需在后续登记时核查。[支持的扩展名](../../src/image_auto_classifier/image_files.py)

| 根目录 | 用途说明 |
|---|---|
| `<pool_root>` | 从以平铺文件为主的待整理目录取样，评估自然分布 |
| `<dataset_root>` | 抽样复核已按 `<分组>/<角色>/` 组织的目录，获取已知正例与易混对 |
| `<download_batch>` | 从下载批次独立抽样，检查跨来源重复和分布差异 |

已按分组组织的目录可在图库中按「一级目录=作品分组、二级目录=角色」原位登记，各来源在真实待处理队列中的占比，应由实际输入抽样估算。

在只读查看本地 `datasets/library/library.sqlite3` 时，维护者可通过 SQLite 只读连接核对下列聚合（图库统计会随人工操作动态变化）：

| 证据 | 核对要点 | 实施含义 |
|---|---|---|
| 原图来源 | `asset_sources` 中 `source_kind='original_dataset'` 的条目数与唯一 SHA-256 数 | 保留同一 SHA 的多个来源路径。计数、标注和切分使用资产身份 |
| 全图库与作品组 | `assets` 中的总资产数与显式 `group_id` 数量 | 补跨源同作品关系。既有快照还会沿原图 SHA 与缓存关联推导分组 |
| 词表 | 活跃 `character` 与 `collection` 标签 | 逐项核验角色身份并锁定词表版本。数量统计无法证明条目都是单一角色 |
| 人物监督 | 活跃人物 `present` / `absent` / `reviewed=1` 计数 | 关注漏标和明确负例数量，真实画面包含关系需逐图确认 |
| 已登记集合 | 多人图与单人图的标签数分布 | 登记数量不代表画面人数，多人测试集需从原始输入主动抽样 |
| 验证面板 | 有独立正负支持的标签数、Macro AP 与校准接受率 | 独立金集另测整图集合、多余人物、遗漏人物及覆盖 |

本表的图库字段可由 [SQLite 表定义](../../src/image_auto_classifier/library/schema.py) 和 [快照成员读取逻辑](../../src/image_auto_classifier/library/catalog.py) 对照。历史报告位于本地 `logs/multilabel-runs/unified-20261118-175437-7c8828/report.json`。复查人物监督时保留每个来源分组，避免把批量归档与逐图复核合并计算。

```sql
SELECT a.source, a.value, a.reviewed, COUNT(*) AS label_rows,
       COUNT(DISTINCT a.sha256) AS assets
FROM asset_tags AS a JOIN tags AS t ON t.id = a.tag_id
WHERE t.active = 1 AND t.kind = 'character'
GROUP BY a.source, a.value, a.reviewed;
```

## 2. 登记与身份词表

**本期按单帧静态图处理（`static_only`）。** 扩展名用于初筛。解码时再检查容器、帧数和实际像素。可解码且只有一帧的支持格式才进入打标。有动画帧的 WebP/APNG、多图 HEIC、GIF、视频及其他未支持格式，按路径记为 `error` 并附 `unsupported_media` 或 `multi_frame`。读取失败、零字节、损坏和本机缺少 HEIC 解码器分别记录原因。给每项保留来源、相对路径和批次项 ID，已算出 SHA 时再附 SHA。所有这些情况的机器人物集合均为 `null`，不写正式空集。修复文件、恢复挂载或安装解码器后可重试，原记录保留供对账。

1. 对三个根先记录文件清单、来源标识、相对路径、长度、修改时间、读取状态。分批读取原始字节计算 SHA-256，记录哈希时检查文件在读取期间是否变化。保留多路径到同一 SHA 的关系，缺失、并发改变、读失败、解码失败分别进入重试清单。以原始字节作身份，EXIF 方向校正后的像素用于特征提取。
2. 当前 `register_original_dataset` 会更新唯一的 `original_dataset_root`，原图复核视图按该键选择来源。实施多根支持时，将已登记根迁入来源表，为各根保留路径查询、上次扫描进度和可读状态，再登记另两个目录。无目录映射的下载根只产生来源记录。重复扫描、移盘后重新定位、同名文件异内容和多根掉线都要覆盖。旧库先做一致性备份，在副本验证三源共存与人工标注保留，再迁移工作库。[原图登记](../../src/image_auto_classifier/library/original_import.py) · [原图复核视图](../../src/image_auto_classifier/library/original_review.py)
3. 从活跃 `character`、历史映射和现有别名生成待核对清单。每个实体记录稳定 ID、作品、规范名、别名、辨识参照图、是否可训练与是否可发布。先做 Unicode NFC 和大小写规范化，再核实同名实体（例如同一角色名在不同作品命名空间下需保留作品作用域）。由负责人明确身份规则、组合文件夹拆解与系列名称指代，保留映射原值与人工决议，冻结词表摘要供训练、推理和验收共同使用。映射格式见 [originals.example.json](../../configs/legacy_label_maps/originals.example.json)。
4. 正式人物标签只引用已确定的角色实体。作品、收藏夹、分级、未知人物、无人物、易混和待复核存入相应的元数据字段。`OUTOFTAG` 历史记录需区分无人物、全为词表外人物、图像不可辨和历史范围不明。范围不明先复核。新角色入表后，用旧词表审核过的空集仍绑定原词表版本。

## 3. 人工标注约定

| 画面或来源 | 记录动作 | 可用于训练或验收的内容 |
|---|---|---|
| 同一角色同图多次出现，含多格、镜像、不同服装 | 按出现处记录可见依据，去重得到一个规范 ID | 图级正例一次。有框的多个出现处仍可作实例训练 |
| 两名以上角色、角落小人、前景遮挡后景 | 按画面区域依次扫视，并用原分辨率放大。分别核对候选。给小角色或有争议角色记录框或点 | 可辨的每个角色各取一个 ID。没有全图审核的样本标为部分标注 |
| 已知角色与陌生角色同图 | 写入可辨的已知 ID，另记 `has_out_of_vocab`。在图鉴仍不能判断是否属于词表时记为身份待定 | 已知角色可做正例。无法确认全体词表内角色的图保留复核状态 |
| 纯背景、全为词表外角色、身份难辨 | 分别记录无人物、仅词表外、身份待定。标注者需检查全图 | 前两种经完整审核可给出正式空集。待定图片单列并统计 |
| 名字仅在文字、文件名、作者签名或水印出现 | 查验画面中是否实际描绘该角色。对清晰可辨的海报内角色、倒影等按同一可见规则记录 | 单独文字和画风只作检索线索。边界争议附裁决例图 |
| 目录映射、旧分类、公开模型输出、自动归档 | 分开记录证据来源、版本、候选分数、人工是否逐图确认 | 弱正例单独入训练对照。保持未审身份为 unknown，禁止进入金标准 |

**标注范围。** 为每条审核保存资产 SHA、词表版本、已确认存在的 ID、已确认不存在的 ID、此次审核的 ID 范围、是否全词表完整审核、难以辨认与词表外标志、审核员、时间及变更历史。完整审核针对冻结词表，才可将未列出的成员当作已确认负例。部分审核只给显式判断过的角色监督。成对易混人物须分别确认存在和不存在。图级标签通过规范 ID 的集合等价比较。裁剪和人物框使用独立证据表或记录，绑定同一原图。

**复核与仲裁。** 首选两人独立盲标。为每张盲测图生成随机工单 ID。两位审核者各自在原图、同一词表和参考图鉴上填写完整集合与上述状态。隐藏来源目录、旧标签、模型输出及对方判断。两人提交后，对集合差异、空集、全词表审核状态或身份未决的冲突交第三人裁决。保存两次原始答案、裁决结果和理由，真值冻结后才解锁机器输出。

如当前只有一名审核者，可建立单人参考面板。间隔一段时间后随机打乱任务，遮蔽上次答案和机器输出，再次标注。逐图注明“同人复判”，保留两次记录，分歧和身份争议维持未决。有第二人时优先独立核查分歧图，并随机抽核原本一致的图片。报告标明单人/双人数量、一致率、仲裁和未决比例、未决图难度分布及参考真值的局限。作品与训练数据之间的独立性、模型输出对标注者的遮蔽，和审核者人数分别记账。

## 4. 作品分组与抽样

1. **先连跨来源作品，再分配用途。** 三个根共用 SHA 索引。串起完全相同的原图、原图与缓存的已知关系、可信的来源作品标识。对缩放、裁剪、调色、翻转、文字覆盖和多页差分，用感知哈希与图像特征近邻召回疑似对，人工检查跨来源和跨分区边。旧 dHash 工具可复用指纹与候选检索，但其入口只读旧任务划分文件，实施时应接入三源清单。相似角色的两张独立作品不能只凭同角色或同构图合并。[近重复工具](../../scripts/audit_near_duplicates.py)
2. **分配单位是独立作品组。** 将可信关联取连通分量，记录每条边的原因。对大分量、弱边串联和角色相似引起的疑似误并优先复核。图级真值仍逐个 SHA 记录，裁剪版可能失去人物。沿用既往训练曝光历史。训练、选模验证、校准、封存盲测之间的交叉作品进隔离区。每次快照校验集合交集、跨分区近邻及先前模型的曝光历史。直接用于挑选难负例、训练检索图库、调整阈值或人工观察过模型结果的作品，均记入对应用途。公开预训练数据的未知重叠单列局限。可另抽新到库作品验证。[历史划分与隔离逻辑](../../src/image_auto_classifier/multilabel/snapshot.py)
3. **分开建自然面板和困难面板。** 自然面板按目标输入来源、到库批次和作品组概率抽样，入样时固定样本 ID、分层权重和随机种子。随机部分保留无命中图。另建多人、同人重复、跨作品同名、易混近亲、小角色、遮挡、3D、新画师、无人物及词表外压力集。压力集可有意过采样，仅单列报告。若先均分来源，再报告总体，必须用真实部署来源占比加权。占比未知就报告分来源结果。
4. **主动学习只扩训练池。** 按每标注小时新增的独立多人作品、稀有角色正例和明确易混负例跟踪收益。优先看全图与局部模型不一致、易混 ID 冲突、同一来源重复命中、模型疑似漏人的图，再保留随机探索配额。对训练池可展示候选加速审核，另存候选曝光状态。封存面板保持盲标。

## 5. 从第一轮开始执行

- **第一批约 120 个独立作品组。** 这是估算工时和试行标注规范的一批样本。每个根先抽 40 组，组内抽一张原图。随机部分与刻意补充的多人、词表外和困难样本分开记账，实际比例留档。首轮选两个以上来源中有支持且包含易混对的一组人物，并保留词表外干扰。若只上线部分角色，逐图记录其余已辨认角色与未覆盖原因，展示实际可覆盖范围。
- **先实测标注速度。** 假设独立审核每人每图 60–120 秒，20% 图片各需额外仲裁 2–4 分钟，则 120 张约需 4.8–9.6 人时。另计培训、图鉴整理、找不到身份和抽样成本。记录实测中位数和慢端分位数，按“图片数 × 两人平均审核分钟 + 分歧数 × 仲裁分钟”重新排期。试行例图和讨论过的争议图用于培训与开发。
- **第二批按证据缺口扩样。** 输出每个角色按来源和作品组统计的强正例、明确负例、多人、小角色、选模/校准/盲测支持数，以及未知比例。为训练补易混负例，为评估补来自实际输入的完整盲标。校准、发布与覆盖的样本量和放行规则遵循[效果验收](evaluation.md)。稀有角色可持续积累，缺证据时保留人工候选。
- **本机运行预算。** 针对常见 8 GB 显存 GPU 与 32 GB 系统内存环境（支持 CUDA 与 bf16），建议优先原地读取、按 SHA 复用特征、分批提取、记录峰值显存和吞吐。每次缓存前按“记录数 × 每条向量字节数 × 实际视图数”估算，另留索引、临时文件、模型和可回滚的磁盘空间。例如 10 万条记录各存 1 个 768 维 FP16 向量约占 146 MiB，区域数增加会成比例放大。实际按唯一 SHA、视图尺寸与模型版本计。先测一批，空间不足时缩小批次和缓存范围。

### 立即抽开发试标的候选路径

可在项目根目录用 PowerShell 7.2 或更高版本运行。以下命令递归枚举三个根，对每个支持后缀的路径，用固定种子、来源 ID 和相对路径计算散列排序，每源保留最小的 60 项。该散列用于抽样，后续用原图字节计算内容 SHA。运行中每源只保留有限个候选，原图仅读取目录元数据。成功后在 `logs/character-tagging/` 生成带唯一名称的 JSON 清单，同一批路径重跑可复现相同名单。没有登记图库、移动原图或覆盖历史清单的步骤。

```powershell
$ErrorActionPreference = 'Stop'
$seed = 'av-pilot-20261119-v1'
$limit = 60
$roots = [ordered]@{ pool = '<path/to/pool>'; datasets = '<path/to/datasets>'; download = '<path/to/downloads>' }
$suffixes = @('.jpg', '.jpeg', '.png', '.webp', '.heic')
$walk = [IO.EnumerationOptions]::new()
$walk.RecurseSubdirectories = $true
$walk.IgnoreInaccessible = $false
$walk.AttributesToSkip = [IO.FileAttributes]::ReparsePoint
$sources = [Collections.Generic.List[object]]::new()
foreach ($id in $roots.Keys) {
    $root = [IO.Path]::GetFullPath($roots[$id])
    $best = [Collections.Generic.SortedList[string,string]]::new([StringComparer]::Ordinal)
    $seen = 0
    $files = [IO.Directory]::EnumerateFiles($root, '*', $walk).GetEnumerator()
    try {
        while ($files.MoveNext()) {
            if ([IO.Path]::GetExtension($files.Current) -notin $suffixes) { continue }
            $seen++
            $rel = [IO.Path]::GetRelativePath($root, $files.Current).Replace('\', '/')
            $bytes = [Text.Encoding]::UTF8.GetBytes("$seed`n$id`n$rel")
            $rank = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes))
            $key = "$rank/$rel"
            if ($best.Count -eq $limit) {
                if ([StringComparer]::Ordinal.Compare($key, $best.Keys[$limit - 1]) -ge 0) { continue }
                $best.RemoveAt($limit - 1)
            }
            $best.Add($key, $rel)
        }
    } finally { $files.Dispose() }
    $sources.Add([ordered]@{ id = $id; root = $root; eligible_paths = $seen; paths = @($best.Values) })
}
$manifest = [ordered]@{ seed = $seed; per_source_limit = $limit; sources = $sources }
$dir = [IO.Directory]::CreateDirectory((Join-Path $PWD 'logs/character-tagging'))
$dest = Join-Path $dir.FullName ('pilot-candidates-' + [guid]::NewGuid().ToString('N') + '.json')
$stage = $dest + '.partial'
$file = [IO.File]::Open($stage, [IO.FileMode]::CreateNew)
$writer = [IO.StreamWriter]::new($file, [Text.UTF8Encoding]::new($false))
try { $writer.WriteLine(($manifest | ConvertTo-Json -Depth 6)) } finally { $writer.Dispose() }
[IO.File]::Move($stage, $dest)
Write-Output $dest
```

60 项含备选，尚未按作品去重。按清单顺序检查解码和内容 SHA，在三个来源之间审查同作品、转载与差分。登记每个跳过项、作品组及归属来源。一个作品只占一个名额，每源目标取 40 个不同组，跨来源归属规则先固定。来源未满时可提高 `$limit` 并沿用同一种子，前面候选顺序保持稳定。将定向补充的困难图另记抽样方式。首次完成的 120 组只用于培训、开发和工时测量，登记为已曝光。用于正式盲测的作品另行按验收协议抽取和封存。

阶段交付为可重建的三源清单与错误计数、冻结的角色词表与映射决议、作品关联边与冲突清单、分区及历史曝光清单、已记录审核范围的训练批、注明审核人数与可信度的复核和仲裁记录、按来源与困难类型的支持数表。原图保留在用户现有路径，持久化清单只引用原图。
