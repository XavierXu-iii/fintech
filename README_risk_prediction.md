# 风险预测初探运行说明

本目录下的 `risk_prediction.py` 用于完成期末项目第三部分：基于货品描述、海关 HSCODE 表和保险除外标的表，生成承保风险代理标签。

## 运行方式

在 `D:\study\金融科技前沿` 下运行：

```powershell
$env:PYTHONUTF8='1'
& 'C:\Users\18706\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' risk_prediction.py
```

默认读取 `期末数据` 文件夹，并输出到：

```text
outputs/risk_prediction/
```

## 主要输出

- `risk_predictions.csv`：逐条货物描述的风险标签、风险分数、HS CODE 映射和触发原因。
- `risk_level_distribution.csv`：High / Medium / Low / Review 分布。
- `risk_theme_distribution.csv`：风险主题分布。
- `major_category_risk_summary.csv`：海关大类维度的风险汇总。
- `manual_review_samples.csv`：每个风险等级抽样，用于人工核查规则是否合理。
- `analysis_summary.json`：本次运行统计和内置测试结果。
- `report_ppt_notes.md`：可直接改写进报告和 PPT 的文字框架。
- `*.svg`：报告/PPT 可用的三张图表。

## 解释口径

本脚本输出的是“承保风险/人工复核风险”的代理标签，不是赔付概率。由于原始数据没有历史赔案、损失金额、货值、航线、包装和温控条件，报告中不要把 `risk_score` 解释成真实出险概率。

如果第二部分同学后续给出更好的分类标签，只需要把脚本中的 `major_category` 输入替换为他们的分类结果，风险打分和报告分析逻辑可以继续沿用。
