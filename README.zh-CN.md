# ARDY-Lite

[English](README.md) | 简体中文

**运行 [NVIDIA ARDY](https://github.com/nv-tlabs/ardy) 文本生成动作，显存从约 15 GB 降到约 2 GB。**

ARDY 本身很小，但负责读取提示词的 Llama 3 8B 编码器很大。ARDY-Lite 用一个小型编码器替换它，ARDY 自身的权重保持不变。

![侧手翻、街舞、回旋踢、霹雳舞、忍者、K-pop 和芭蕾旋转：原版、Qwen3 与 ModernBERT 编码器对比](media/compare.gif)

*三者只有文本编码器不同：噪声相同，随机种子为 0，没有重新抽取。提示词是人工挑选的炫酷动作，拖尾仅为视觉效果。*

| | 原版 | ARDY-Lite Qwen3 | ARDY-Lite ModernBERT |
|---|---|---|---|
| 编码器大小 | 8B，14.1 GiB | 0.6B，1.19 GiB | 0.17B，0.35 GiB |
| 编码器 + ARDY（`nvidia-smi`） | 15.63 GiB | 2.69 GiB | 1.85 GiB |
| 每条提示词耗时（RTX 5090） | 27 毫秒 | 9 毫秒 | 5 毫秒 |
| NVIDIA 基准测试，R@3 | 69.2 | 69.2 | 69.3 |
| 外部来源提示词，R@3 | 37.5 | 36.3 | 36.5 |
| 428 个少见动作（只给名称） | 79% | 76% | 74% |
| 权重 | [LLM2Vec](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised) | [Hugging Face](https://huggingface.co/k3scat/Llama-3-ARDY-Lite-Qwen3-0.6B) | [Hugging Face](https://huggingface.co/k3scat/Llama-3-ARDY-Lite-ModernBERT) |

R@3 表示生成的动作与其对应提示词的匹配度排进前 3 名的比例。基准测试上这么小的差距属于随机波动，并不代表更好。外部提示词共 1,000 条，由与训练文本无关的人撰写，对原版来说同样很难。最后一行表示只输入动作名称（例如 “wing chun”，咏春）时动作正确的比例；我们的模型训练过这些名称，[详情见此](docs/RESULTS.md#named-moves)（英文）。

**该选哪个？** 默认选 Qwen3，遇到新的措辞时，它的向量更接近原版。两者在动作测试中的得分差不多，显存非常紧张时选 ModernBERT。

## v0.2 更新：动作名称

![江南 Style、波动拳、咏春、龟派气功和剑道：原版、v0.1 与 v0.2 对比](media/named.gif)

*提示词里只有动作名称。三者噪声相同，随机种子为 0。这些动作是特意挑选的，因为 v0.1 做不好。*

v0.1 经常做错动作数据集中少见的动作。v0.2 用更多动作名称和简短指令继续训练。在训练过的 428 个少见动作上，正确率从 68% 提高到 76%（Qwen3）和 74%（ModernBERT）。在普通提示词上，与 v0.1 的差距都在随机波动范围内。

## 使用方法

先安装 [ARDY](https://github.com/nv-tlabs/ardy)，然后运行：

```sh
pip install git+https://github.com/k3scat/ardy-lite
```

```python
from ardy.model import load_model
from ardy_lite import ArdyLiteEncoder

encoder = ArdyLiteEncoder.from_pretrained("k3scat/Llama-3-ARDY-Lite-Qwen3-0.6B")
model = load_model("soma", text_encoder=encoder)  # 也支持 core、core8、g1、g18、soma-kimodo
```

**ARDY 交互式演示：** 在 `scripts/interactive_demo/loading.py` 中，让 `_build_text_encoder` 返回这个编码器：

```python
from ardy_lite import ArdyLiteEncoder
return ArdyLiteEncoder.from_pretrained("k3scat/Llama-3-ARDY-Lite-Qwen3-0.6B", device=device)
```

然后删除 `.cache/text_embeddings`。演示程序只按提示词文本缓存向量，不删除就会继续使用旧编码器的结果。

**只需要向量：** `vectors, _ = encoder(["A person waves."])` 返回形状为 `[1, 1, 4096]` 的张量，请不要做归一化。如需在 CPU 上运行，请传入 `device="cpu"`，每条提示词约 100 毫秒（Qwen3）或 30 毫秒（ModernBERT）。

## 显存

![ARDY 搭配不同编码器时的显存占用](media/memory.png)

ARDY 也可以把原版编码器放在 CPU 上运行，同样能省下显存，但在我们的测试中需要 15 GB 内存，每条提示词约 1.4 秒；这两个小模型只需 0.02-0.06 秒。

## 质量

![各编码器的质量损失](media/quality.png)

*图中数值为比原版低多少个 R@3 百分点，线段右端是 95% 上限，越靠左越好。*

- **动作中途切换提示词、姿态和路径约束：** 两个模型都没有明显损失。
- **ARDY 的全部六个检查点**（SOMA、Core、G1）都用两个模型测试过。
- 完整数据、方法和注意事项见 [docs/RESULTS.md](docs/RESULTS.md)（英文）。

![五种编码器执行同一条拳击提示词](media/encoders.gif)

## 局限

- **没有训练过的动作名称仍可能失败。** 在 35 个原版能做好的此类动作上，v0.2 的正确率为 54%（Qwen3）和 66%（ModernBERT），原版为 86%。直接描述动作比只写名称更可靠。
- 只支持英文提示词。目前还没有做过真人对照评分。
- 无论使用哪种编码器，ARDY 本身都经常忽略同一条提示词里的动作顺序。请把动作逐条发送。

## 试试自己的提示词

一个并排对比的网页工具，支持实时输入提示词和盲测：

```sh
git clone https://github.com/k3scat/ardy-lite && cd ardy-lite
cd web && bun install && bun run build && cd ..
pip install -e ".[eval]"
python -m ardy_lite.serve k3scat/Llama-3-ARDY-Lite-Qwen3-0.6B k3scat/Llama-3-ARDY-Lite-ModernBERT    # 端口 8787
```

加上 `teacher` 可以同时对比原版编码器（需要多约 15 GB 显存）。如需让局域网内的其他设备访问，请加上 `--host 0.0.0.0`；服务器没有登录验证。

如需重新训练或复现测试，见 [docs/REPRODUCE.md](docs/REPRODUCE.md)（英文）。

## 许可与致谢

代码：Apache 2.0。权重：**Built with Meta Llama 3.** 训练目标是拟合一个基于 Llama 3 的编码器的输出，因此按 [Llama 3 许可证](https://llama.meta.com/llama3/license/)发布。该许可证限制使用 Llama 3 的输出来改进其他语言模型，是否适用于这类小型编码器尚不明确，商用前请自行确认。ARDY 的权重另有 NVIDIA 自己的许可证。

本项目基于 [ARDY](https://github.com/nv-tlabs/ardy)、[Kimodo](https://github.com/nv-tlabs/kimodo)、[LLM2Vec](https://github.com/McGill-NLP/llm2vec)、[Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) 和 [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base)。训练文本来自 NVIDIA 的 [SEED Timeline Annotations](https://huggingface.co/datasets/nvidia/SEED-Timeline-Annotations)（CC BY 4.0，经过筛选、改写和组合）、[HumanML3D](https://github.com/EricGuo5513/HumanML3D)，以及由语言模型编写的提示词。

感谢 [mizu1/ardy-0.5b](https://github.com/mizu1/ardy-0.5b) 率先在 ARDY 上尝试这个思路，也感谢 [ubaada 的 Kimodo 适配器](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter)。

本项目与 NVIDIA 和 Meta 没有关联。
