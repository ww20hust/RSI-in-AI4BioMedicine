# 从这里开始 · START HERE

给临床医生、医学生和医学研究者：**不用写代码**，把数据文件交给它，回答两个问题，
拿到一份可以放进病例讨论或科研汇报的报告。

If you read English better, the same page in English is at the bottom
([English](#english)).

---

## 一、它能帮你做什么

你有一份表格数据（Excel 或 CSV），想回答类似这样的问题：

- 哪些病人术后容易复发？
- 哪些指标能预测治疗有没有效？
- 化疗后出现严重不良反应的人有什么共同特征？

它会自动尝试多种建模方案，用统计学检验逐一筛选，最后告诉你：

1. **能不能预测** —— 用一个 0 到 1 之间的分数（AUC 或类似指标），并解释这个分数意味着什么；
2. **这个结果可不可信** —— 自动检查数据泄漏、样本太小、结果「好得反常」等问题；
3. **下一步该做什么** —— 包括哪些变量重要、需要补充什么数据。

它**不是**诊断工具，也不会替你做临床决策。它做的是：把数据里存在的规律找出来，
并诚实告诉你这个规律有多可靠。

---

## 二、安装（只需做一次）

需要电脑上装有 Python 3.10 或更新版本。

```bash
pip install rsi-bio[data]
pip install openpyxl
```

> `openpyxl` 用来读取 Excel 文件。如果你只用 CSV，可以跳过第二行。

装好后检查一下：

```bash
rsi-bio doctor
```

如果看到 numpy、pandas、sklearn 都是 `✓`，就准备好了。

**如果上一步报错**，说明缺了必要的组件。命令会明确告诉你缺哪个、运行哪一句安装。
把那一句复制粘贴运行即可。

---

## 三、一次分析（三步）

### 第 1 步：先看看文件能不能读

```bash
rsi-bio check-data 我的数据.xlsx
```

它会告诉你：读到了多少行多少列、用的是哪个工作表、它认为哪一列是你要预测的结果。
**这一步不建模、不花时间**，只是让你确认没读错。

### 第 2 步：正式分析

```bash
rsi-bio beginner 我的数据.xlsx
```

它会问你两个问题：

1. **哪一列是你要预测的结果？** —— 它会列出可能是结果的几列，并说明每列有几种取值。
   你只要输入编号。
2. **你想回答的临床问题是什么？** —— 一句话，可以直接回车跳过。

然后它开始尝试各种方案（通常 1–5 分钟），最后在 `runs/你的文件名/` 下生成报告。

### 第 3 步：打开报告

```
runs/我的数据/
  总结.md      ← 两页纸的中文总结（用记事本或任何编辑器打开）
  报告.html    ← 图文报告，双击用浏览器打开，可以直接打印成 PDF
  TASK_REPORT.md  ← 技术细节（给会写代码的同事看）
```

**把 `报告.html` 发给合作者**，或者打印出来放进汇报材料。它是一个独立文件，
不需要联网、不需要装任何东西就能打开。

---

## 四、数据应该长什么样

**最理想**：一行一个病人（或一个样本），一列一个变量，最后一列是你要预测的结果。

```
住院号,年龄,肿瘤大小,淋巴结阳性数,分级,是否复发
H100001,58,2.4,3,II,0
H100002,67,3.8,7,III,1
```

### 它会自动处理的常见情况

| 你的数据是这样 | 它会怎么做 |
|---|---|
| `.xlsx` Excel 文件 | 直接读，不用转成 CSV |
| 中文编码（GBK） | 自动识别，不会变成乱码 |
| 表格上方有标题、日期、医院名 | 自动找到真正的表头 |
| 数据在第 3 个工作表 | 自动选行数最多的那个表 |
| 分号分隔、制表符分隔 | 自动识别分隔符 |
| 结果列只有两种取值（是/否） | 按二分类分析 |
| 结果列是连续数值（血压、浓度） | 按回归分析 |
| 阳性比例很低（比如 8%） | 自动改用更适合不平衡数据的指标，并提醒你 |

### 需要你自己处理的

- **至少约 50 行数据**。少于这个数，结果波动很大，结论不可靠。它会提示你。
- **每一列的含义要能看懂**。列名是 `V1`、`V2`、`col3` 的话，报告读起来会很吃力。
- **结果列不能缺太多**。如果一半以上的行没有结果，分析会做不下去。

---

## 五、怎么读报告

报告**开头就是结论**，然后才是分数。按这个顺序看：

### 1. 最上面的横幅

- **绿色**：「可信度检查：通过」—— 没有发现明显问题，可以往下看。
- **黄色**：有需要你注意的地方（比如样本偏少）。
- **红色**：「这个结果不能直接使用」—— 数据里有问题，**必须先修**。它会把问题用中文写清楚。

### 2. 分数

报告用两句话解释每个指标是什么意思。以 AUC 为例：

> 随机取一个阳性、一个阴性，模型把阳性排在前的概率。0.5 等于瞎猜，1.0 是完美，
> 临床上 0.7–0.8 算中等，0.8–0.9 良好。

所以 **AUC 0.85 的意思是**：随便挑一个会复发的和一个不会复发的病人，
模型有 85% 的概率把会复发的那个人排得更靠前。

### 3. 「做了什么」这一段

如果它说「用最简单的线性方法直接得到 0.89，更复杂的方案没有超过它」——
**这是好消息，不是坏消息**。意思是：你给的临床变量本身已经足够有信息量，
不需要复杂的模型。

### 4. 可信度检查

最常见、也最需要你处理的三种：

| 报告里写的 | 实际意思 | 怎么办 |
|---|---|---|
| 「有一列本身就是结果」 | 你的表里有一列直接写着答案（比如结果列旁边还有一列「出院诊断」） | 加 `--exclude 那一列的名字` 重新运行 |
| 「分数完美」 | AUC 是 1.000。真实医学数据几乎不会这样 | 检查有没有重复行、或者某一列里藏着答案 |
| 「样本太少」 | 测试集不足 60 例 | 增加数据，或者把结论当作初步线索 |

---

## 六、常见问题

**问：报告里的「改进后」和「起点」一样，是不是没成功？**

不是。它的意思是：最简单的线性方法已经做到了最好，更复杂的模型没有更好。
这在临床数据里非常常见——你选的变量本身就很关键。

**问：它能告诉我哪个变量最重要吗？**

技术报告（`TASK_REPORT.md`）里有单变量关联分析，每个变量都有统计显著性。
面向临床的总结暂时没有列出，因为「相关」不等于「因果」，需要结合你的临床知识判断。

**问：结果能直接写进论文吗？**

可以作为**探索性分析**的结果。正式发表前需要：
- 在独立队列上验证（另一个医院、另一段时间的数据）；
- 把 `报告.html` 和方法学细节（`TASK_REPORT.md`）一起交给统计合作者复核。

**问：数据会被上传吗？**

不会。所有计算都在你自己的电脑上完成，不联网。

**问：中文列名会不会出问题？**

不会。中文列名、GBK 编码、中文工作表名都能正确处理。

**问：我不想被问问题，想批量跑很多文件。**

加 `--yes` 和 `--target`：

```bash
rsi-bio beginner 数据1.xlsx --target 是否复发 --yes
rsi-bio beginner 数据2.xlsx --target 是否复发 --yes
```

---

## 七、参数速查（需要时再用）

```bash
rsi-bio beginner 数据.xlsx \
    --target 结果列名 \          # 指定要预测的列（不问你就写这个）
    --question "术后是否复发" \   # 临床问题，会写进报告
    --exclude 住院号 姓名 \       # 排除不需要建模的列
    --generations 40 \            # 尝试更多方案（默认 25）
    --lang en \                   # 生成英文报告
    --yes                         # 不提问，全部自动决定
```

---

## 八、给会写代码的同事

这个工具也有完整的编程接口和 agent 接口。如果你要把分析接入流水线、
在 Jupyter 里批量跑、或者从 Claude Code / Cursor 里调用：

- 命令行完整参数：`rsi-bio task --help`
- Python 接口：`from rsi_bio.core.task_rsi import run_task_rsi`
- 给 AI agent 用：`docs/HARNESSES.md`
- 方法学和统计学细节：`docs/GATE.md`

---

<a id="english"></a>

## English

**RSI-Bio** takes a table of clinical data and a question, tries several modelling
approaches, keeps only those that survive statistical checks on held-out data, and
writes a report you can read, print, and share.

### Install once

```bash
pip install rsi-bio[data]
pip install openpyxl        # only needed for .xlsx files
rsi-bio doctor              # check everything is ready
```

### Analyse in three steps

```bash
rsi-bio check-data my-data.xlsx      # 1. see what it reads (fast, no modelling)
rsi-bio beginner   my-data.xlsx      # 2. answer two questions, wait 1–5 minutes
open runs/my-data/report.html        # 3. read the report
```

It asks two things: which column is the outcome, and what clinical question you
want to answer. Everything else — the metric, the validation split, the model
family — is inferred and shown back to you in plain language.

### What it handles for you

Excel workbooks (with title rows and multiple sheets), GBK-encoded Chinese CSVs,
semicolon/tab delimiters, imbalanced outcomes, missing values, and files where the
header is not on the first row.

### How to read the result

The report leads with the conclusion, then the score together with what it means,
then the trust checks. A **green** banner means nothing suspicious was found; a
**red** banner means the result must not be used until the named problem is fixed
(most often: a column that restates the outcome).

If the report says *"the simplest linear method already reaches 0.89 and nothing
more complex beat it"* — that is a result, not a failure. It means the variables
you supplied are already informative.

### Not a clinical tool

This is exploratory analysis. Before any clinical or publication use, validate on
an independent cohort and have the methodology reviewed.
