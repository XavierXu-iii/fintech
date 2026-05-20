# hf_data 使用说明

这个目录保存当前项目整理后的最终成果，供后续训练、分析和人工复核直接使用。

## 文件说明

- `product_to_cn_code_manual_selected.csv`
  - 最终主表。每条商品描述都有一个 `final_cn_code`。
- `product_to_cn_code_manual_selected_summary.json`
  - 汇总统计，包括样本数、主标签来源、可信度分布、多映射数量等。
- `multi_mapping_6plus_report.md`
  - `6+` 多映射样本说明。展示为什么一条描述会对应 6 个及以上中国海关编码。
- `multi_mapping_6plus_records.csv`
  - `6+` 多映射样本的表格版，便于筛选和人工查看。

## 主表关键字段

- `record_id`
  - 原始 HuggingFace CROSS 记录 ID。
- `product_description`
  - 商品描述。
- `final_cn_code`
  - 强制选出的主标签中国海关编码。
- `final_cn_name`
  - `final_cn_code` 对应的中国商品名称。
- `final_reliability`
  - 主标签可信度。做严格单标签训练时应优先参考这个字段。
- `final_selection_source`
  - 主标签来源，例如单码直接映射、同章多码主码选择、跨章多码强制主码、人工补码。
- `preserve_multi_codes`
  - 是否需要保留完整多标签信息。
- `resolved_cn_codes_json`
  - 完整的中国编码候选列表。对于套装、配件包、多规格、多商品描述，这个字段比 `final_cn_code` 更接近完整事实。

## 推荐使用方式

- 做严格的中国 10 位编码单标签训练：
  - 优先使用 `final_reliability=high` 的样本。
- 做业务侧“主标签”分类：
  - 使用 `final_cn_code` 即可，但建议同时保留 `final_reliability`。
- 做套装/复合商品分析：
  - 使用 `resolved_cn_codes_json`，不要只看 `final_cn_code`。
- 检查极端多映射样本：
  - 直接看 `multi_mapping_6plus_report.md` 或 `multi_mapping_6plus_records.csv`。

## 当前数据口径

- 总记录数：`18,654`
- 所有记录都已填充 `final_cn_code`
- 需要保留完整多编码信息的记录数：`2,816`

## 归档说明

- 为控制 GitHub 包体积，本交付包只保留最终训练实际读取的 CSV 主表，未保留同内容 JSONL 副本和非最终增强训练副本。
