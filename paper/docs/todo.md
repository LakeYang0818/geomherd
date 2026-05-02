# `paper/` 交稿前随手记

交稿前看一眼即可：正文里的数字最好和 **`DATA_SHEET_COLLABORATORS.md`** 对得上，作者自己则以根目录 **`DATA_SHEET.md`** 为准。

## A. 文献 `refs.bib`

- [ ] 逐条对照出版社页面，把字段补全；**`Srinivasan2026`** 仍是占位，换成你们实验里真正当「相关图基线」的那篇。
- [ ] 只在正文里真的 `\cite` 到的键才放进 bib；别再把一大串「也许会用」的条目堆进文件里（以前删掉的那批若要恢复，从 git 里找或按需新建）。
- [ ] 若 related work 里要写 LLM 市场模拟，记得单独加一条真实文献并 `\cite`，别留假 arXiv。

## B. 正文 `main.tex`

- [ ] 跨底物、Vicsek 那一组宏（`\deltaCTZ` 等）还是 TBD 的话，等 **Sprint 2** 跑完、**2E** 汇总进稿后再改数。
- [ ] 灰色 **`\sprintTwo`** 块在 Sprint 2 收尾后要么删掉，要么收成普通段落，别带着「Pending」交 NeurIPS。
- [ ] **`\dataMdSync`** 每次大改 `data.md` 或数字后顺手改一下日期。
- [ ] 上传前确认 `final` / 匿名稿选项符合当年 NeurIPS 要求。

## C. 表里还没填满的格子

下面这些 `.tex` 里还有 **TBD**，一般要等对应 sprint 出数后再从结果目录抄进去（或跑你们的导出脚本）：

| 文件 | 大致等谁 |
|------|----------|
| `tab_lead_time.tex` | 2A、2B（有时还要 4S2） |
| `tab_ablation_summary.tex` | Sprint 4 App E 一类敏感性输出 |
| `tab_appF_veff_bic.tex` | Sprint 3 T2.3 |
| `tab_appF_veff_baselines.tex` | Sprint 3 T3.2 |
| `tab_appF_cck_regression.tex` | 若 CCK 重跑过就再对一遍 |
| `tab_diagnostic_health.tex` | Sprint 4S3 App H |

**`tab_forecasting_mae.tex`** 这边已经有 CWS 的数了，交稿前过一眼有没有和正文宏不一致即可。

## D. 图 `figures/`

- [ ] Sprint 2、4 跑完后，**Vicsek、实数面板、App E、App F** 那几张图最好和最新产物对一下（肉眼看或比对文件时间都行）。
- [ ] **fig1–3、fig5** 仍应对 headline（v34c）和 `paper_assets` 那条生成链，别混进旧 run 的图。

## E. 给合作者看的两份 md

- [ ] **`DATA_SHEET_COLLABORATORS.md`**：Sprint 2/4 落地后，把该删的 **`[ASSUMED]`** 清掉或改成定稿数。
- [ ] **`MASTERPLAN_COLLABORATORS.md`**：文末 Sprint 状态表随 2、4 进度改一改，别和事实脱节。

## F. Overleaf 打包

- [ ] zip 里带上 `main.tex`、`neurips_2026.sty`、`refs.bib`、整个 `figures/`、`tables/` 就够用。
- [ ] 本地或 Overleaf 编译一轮，看 bib 里有没有「改了 key 却忘了正文」的未定义引用。

## G. 预测表里的名字要不要变成 `\cite`

**`tab_forecasting_mae.tex`** 里基线是用纯文字写的。可以二选一：要么给每个基线补 **`refs.bib` + `\cite`**，要么继续纯文字，但要和 related work 里的叫法统一，免得审稿人觉得「表里有人名、正文没文献」。
