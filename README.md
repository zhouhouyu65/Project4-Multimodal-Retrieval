# P4：NumPy 图文编码与检索（已完成版）

深圳大学《Python 程序设计》Project 4 —— 用纯 NumPy 实现真实 OpenCLIP ViT-B-32 的图像编码、文本编码、相似度与对称对比损失。本仓库为**已完成学生版**：原学生包中 TODO-01 ~ TODO-09 共 **45 处**步骤空位已全部填写并通过官方数值检查。

> 课程实验报告：见 `report/` 目录（Overleaf 模板，XeLaTeX 编译）。

## 我的完成清单

| 练习 | 文件与方法 | 空位 | 实现内容 |
| --- | --- | ---: | --- |
| TODO-01 | `image_encoder.py` / `ImageEncoder.patchify` | 3 | 224² 图像切 49 个 32×32 patch，轴重排并展平为 [B,49,3072] |
| TODO-02 | `image_encoder.py` / `MultiHeadAttention.split_heads` | 2 | [B,L,D] → [B,L,H,64] → [B,H,L,64] |
| TODO-03 | `image_encoder.py` / `MultiHeadAttention.__call__` | 11 | Q/K/V 投影、缩放点积注意力、因果掩码、softmax、加权求和与输出投影 |
| TODO-04 | `image_encoder.py` / `TransformerBlock.__call__` | 8 | Pre-LN + 注意力残差 + MLP(GELU) + 第二次残差 |
| TODO-05 | `image_encoder.py` / `ImageEncoder.embed` | 3 | patch 线性投影、拼接 CLS、加位置编码 |
| TODO-06 | `image_encoder.py` / `ImageEncoder.__call__` | 7 | 12 层视觉塔、取 CLS、post-LN、投影到 512 维、L2 归一化 |
| TODO-07 | `text_encoder.py` / `TextEncoder.__call__` | 4 | 12 层因果文本塔、定位 EOT(49407) 池化、投影、L2 归一化 |
| TODO-08 | `clip.py` / `CLIP.similarity` | 1 | 归一化图文向量的余弦相似度矩阵 [N,M] |
| TODO-09 | `clip.py` / `CLIP.contrastive_loss` | 6 | 对称图文对比交叉熵（含可学习温度系数 `logit_scale`） |

## 环境与运行

仅需 Python 3.9+、NumPy、Pillow，无需 GPU、无需联网。

```bash
python -m pip install -r requirements.txt
python -B test.py --check                                  # 数值 + 十案例检查
python -B test.py --text "a person riding a bicycle"        # 文搜图
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"  # 图搜文
python -B test.py --interactive                             # 连续交互，输入 q 退出
```

> 说明：`openclip.npz`（约 585MB，含完整微调权重与 BPE merges）与 `data.csv`（20,000 条原始记录）因超过 GitHub 100MB 单文件限制，已在 `.gitignore` 中排除，不在本仓库分发；本地运行时请将课程提供的原始 `openclip.npz` 放回本目录根下。

## 运行结果（本人本机实测）

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.29e-05
T2I-01 PASS For Naomi Watts, Art Is Like a Tattoo. She Explains How.
T2I-02 PASS Celebrating America, Scoop by Frosty Scoop
T2I-03 PASS Was Mary Todd Lincoln Driven 'Mad' by a Vitamin Deficiency?
T2I-04 PASS Millennial Moms-to-Be Don't Hide the Bump
T2I-05 PASS Using the Airbnb Model to Protect the Environment
I2T-01 PASS The Athletic Lays Off 8 Percent of Staff
I2T-02 PASS Weekend Auto Calendar: Pebble, Pebble Everywhere
I2T-03 PASS In Chengdu, Finding Peace in Parks and Heat in Cuisine
I2T-04 PASS Met Museum Plans Michelangelo Exhibition
I2T-05 PASS Preserving the Past for Museum Visitors of the Future
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

- 图像/文本嵌入与教师 FP32 参考在 `rtol=5e-4, atol=5e-5` 内一致；
- 10 个精选案例（5 文搜图 + 5 图搜文）Top-1 全部命中；
- 真实查询示例：文本 `"a person riding a bicycle"` → 召回「Preserving the Past…」配图；熊猫图 → 正确 caption「A panda relaxing at the Chengdu Research Base…」。

## 模型与文件

- 图像输入 `[B,3,224,224]`，文本输入 `[B,77]`，各输出归一化的 `[B,512]`；
- 图像塔：12 层 Transformer，宽度 768，12 头；文本塔：12 层，宽度 512，8 头；
- 六个原始模块：`preprocess_image.py`、`preprocess_text.py`、`image_encoder.py`、`text_encoder.py`、`clip.py`、`test.py`（入口），另附 `helpers.py`（P1 复用）。

## 复现要点

1. 安装依赖后将课程 `openclip.npz` 放到仓库根目录；
2. `python -B test.py --check` 应输出上述全部 PASS；
3. 任意文本/图片查询验证双向检索。
