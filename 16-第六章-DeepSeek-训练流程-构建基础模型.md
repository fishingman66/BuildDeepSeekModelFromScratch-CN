# 6 DeepSeek 训练流程：构建基础模型


### 本章涵盖

-   组装 DeepSeek-V3 架构
-   构建完整的数据和训练流程
-   使用 DualPipe 并行化实现高效扩展

我们解构了 DeepSeek 的核心创新：多头潜在注意力（MLA）、解耦旋转位置嵌入（RoPE）、DeepSeek 专家混合层（MoE）以及多 Token 预测（MTP）训练目标。我们探讨了相关理论，甚至独立构建了其中一些组件。现在，是时候将所有这些整合起来，从单个组件过渡到一个完整、可运行的系统。

我们将所有这些先进概念集成到一个 PyTorch 模型中，一个“迷你 DeepSeek-V3”，你可以在自己的硬件上从头开始训练它。这个动手过程是真正理解这些理论组件如何在真实训练环境中相互作用的关键步骤。我们的旅程涵盖了整个流程——从原始数据到一个可工作的文本生成模型。

正如图 6.1 中的路线图所强调的，这是我们所开发的理论和架构与实际训练现实相遇的地方。我们将组装最终的 MiniDeepSeek 模型，构建训练它所需的整个框架。这包括一个 prepare.py 脚本来准备数据集，一个 model.py 脚本来定义完整的 MiniDeepSeek 架构，一个 train.py 脚本来协调训练过程，以及一个 sample.py 脚本来加载训练好的模型并生成新文本。

![figure](images/017/001-CH06_F01_Dandekar.png)

##### 图 6.1 本章专注于阶段 3 的第 2 部分。我们采用阶段 2 的核心架构，结合 MTP 和 FP8 等先进的训练技术，构建一个完整的基座模型。我们还将介绍最终的训练创新——DualPipe 并行技术。

一旦我们拥有一个完全训练好的模型，我们将探索 DeepSeek 团队的一个最终创新：DualPipe 并行技术。我们的小型模型设计为在单个 GPU 上进行训练，但真实的 DeepSeek-V3 是一个庞大的分布式系统。DualPipe 是一种专门训练策略，通过克服此类系统固有的通信瓶颈，使得大规模训练成为可能。我们将剖析其核心思想，以了解尖端模型如何进行大规模训练。先从模型的基础——数据——开始。

## 6.1 数据基础：准备 TinyStories 数据集

在我们组装模型之前，我们必须准备训练数据。这个关键的多步骤过程包括选择合适的数据库集、通过分词将原始文本转换为数值格式，并以允许在训练期间高效加载的方式保存它。下面从头构建完整的数据准备管道。

### 6.1.1 选择合适的工具：TinyStories 数据集和 TikToken

对于我们的项目，我们需要一个高质量的数据集，它要足够大以支持有意义的训练，但又不能太大以至于无法在单个消费级 GPU 上管理和训练。这时 TinyStories 数据集就派上用场了。微软研究人员在 2023 年的论文《TinyStories：语言模型可以小到什么程度仍然能够说出连贯的英语？》（[https://arxiv.org/abs/2305.07759](https://arxiv.org/abs/2305.07759)）中介绍了这个数据集，它是由 GPT-3.5 和 GPT-4 生成的短篇故事集合，托管在 Hugging Face 上的 roneneldan/TinyStories。其简单、连贯的英文文本使得即使是小型模型也能学习基本的语言模式，因此非常适合我们的用途。

下一步是分词。我们可以使用官方的 DeepSeek 分词器，但它的词汇量（超过 10 万个 token）是为大规模多语言语料库优化的。对于我们较小的、仅限英文的 TinyStories 数据集，采用更简单的方法效率更高。因此，我们将使用 OpenAI 的 tiktoken 库中的标准 gpt2 分词器。这个强大的字节对编码（BPE）分词器拥有 50,257 个 token 的词汇量，这让我们无需训练自己的分词器，同时为模型提供了坚实的基础来学习。代码的第一步是下载数据集，并用这个分词器处理它。

### 6.1.2 设置环境

在深入代码之前，先设置项目环境。本章的所有代码都可在本书的官方 GitHub 仓库中找到：[https://github.com/VizuaraAI/DeepSeek-From-Scratch](https://github.com/VizuaraAI/DeepSeek-From-Scratch)。我们强烈建议你将其打开以便跟随实现过程。

首先，最佳实践是创建一个虚拟环境来管理我们的项目依赖。这确保了我们安装的包不会与系统上的其他 Python 项目冲突。我们可以使用 Python 的内置 `venv` 模块来创建一个：

```bash
python -m venv venv 
source venv/bin/activate # On Windows, use venv\Scripts\activate
```

虚拟环境激活后，下一步是安装所需的库。对于这个项目，我们需要 PyTorch 来构建我们的神经网络，NumPy 来进行高效的数值运算，datasets 来从 Hugging Face 下载 TinyStories，以及 tiktoken 来使用分词器。可以创建一个 requirements.txt 文件，包含以下内容，再用一条命令安装所有依赖。

##### 表 6.1 requirements.txt 文件

torch 
numpy
datasets
tiktoken

现在我们在终端中运行以下命令来安装这些包：

pip install -r requirements.txt

环境设置完成后，我们就可以开始编写脚本，准备用于训练的数据。

### 6.1.3 prepare.py 脚本：逐步详解

我们的第一个任务是创建一个自动化数据准备过程的脚本。这个脚本命名为 prepare.py，负责四项关键任务：从 Hugging Face 下载原始文本，将其分割为训练集和验证集，将文本 token 化为整数 ID，并将结果以高效的二进制格式保存。

我们将逐步构建 prepare.py，以理解每个步骤背后的逻辑。完整的可执行代码可以在章节的 GitHub 仓库中找到。先从初始的导入和配置开始。

##### Listing 6.2 prepare.py 中的导入和配置

```python
import os
import json
from typing import List
import numpy as np
from datasets import load_dataset
import tiktoken
from tqdm import tqdm

# --- Configuration ---
DATASET_NAME = "roneneldan/TinyStories"  #1
TOKENIZER_NAME = "gpt2"  #2
OUTPUT_DIR = "data/tinystories_tokenized"
VAL_RATIO = 0.05  #3

#1 Hugging Face 数据集标识符  
#2 我们token 化器的参考名称  
#3 我们将使用5%的数据进行验证。  
```

脚本的第一部分定义了我们将要使用的核心组件：`DATASET_NAME` 用于原始文本，`TOKENIZER_NAME` 用于将文本转换为数字。我们还设置了 `VAL_RATIO`，预留一小部分数据用于验证集。这使我们能够无偏地衡量模型在训练过程中对新的、未见过的数据的泛化能力。

配置完成后，脚本的主要部分执行数据准备工作流。它首先加载数据集，创建训练/验证分割，然后初始化 token 化器。`tiktoken` 库使得加载标准预训练 token 化器（如 gpt2）变得简单。我们还提取并存储了 `vocab_size`，这是我们模型在初始化过程中必需的超参数。

##### 清单 6.3 加载数据并初始化分词器

```python
def main():
    """Main function to download, tokenize, and save the dataset."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Load the dataset from Hugging Face
    dataset = load_dataset(DATASET_NAME)['train']  #1

    # 2. Create train and validation splits
    split_index = int(len(dataset) * (1 - VAL_RATIO))
    train_dataset = dataset.select(range(split_index))
    val_dataset = dataset.select(range(split_index, len(dataset)))

    print(f"Dataset split into {len(train_dataset):,} train...")

    # 3. Initialize the BPE tokenizer
    enc = tiktoken.get_encoding(TOKENIZER_NAME)  #2
    vocab_size = enc.n_vocab #3
    print(f"Tokenizer loaded. Vocab size: {vocab_size}")

    # ... (tokenization and saving logic comes next)

#1 从 Hugging Face 加载原始文本数据  
#2 实例化 gpt2 BPE 分词器  
#3 从分词器获取词汇表大小  
```

接下来，代码通过分词器处理每个故事的原文本。`encode_corpus` 函数遍历每个文本样本，将其编码为一系列整数 ID，并追加一个特殊的文本结束（`<|endoftext|>`）token。这个 `eot_token` 充当分隔符，将所有独立故事连接成一个巨大的 token 流，同时在训练过程中仍然向模型指示文档边界。


注意  `<|endoftext|>` 分隔符的作用类似于指令微调模型中的聊天模板。聊天模板用特殊 token（例如，系统、用户和助手角色的 token）包装每个回合，以便模型能够识别谁在说话以及每条消息的开始和结束。我们的预训练语料库只需要文档边界，因此一个文本结束 token 就足够了；当你稍后微调对话模型时，这个思路可以扩展到完整的角色感知模板。


生成的 token ID 流被存储为 `uint16` 整数的 NumPy 数组。使用 `uint16`（无符号 16 位整数）是一种内存优化；因为我们的词汇表大小（50,257）小于 `uint16` 的最大值（65,535），我们可以使用这种更紧凑的数据类型，而不是标准的 32 位或 64 位整数，从而节省大量磁盘空间。

##### 清单 6.4 token 编码函数

```python
def encode_corpus(texts: List[str], enc: tiktoken.Encoding) -> np.ndarray:
    """Encodes a list of texts into a single flat stream of token IDs."""
    all_ids = []
    eot_token = enc.eot_token  #1
    for text in tqdm(texts, desc="Encoding texts"):
        ids = enc.encode(text)
        all_ids.extend(ids)
        all_ids.append(eot_token)  #2
    return np.array(all_ids, dtype=np.uint16)  #3
# Inside main():
# 4. Tokenize the datasets
train_ids = encode_corpus([ex['text'] for ex in train_dataset], enc)
val_ids = encode_corpus([ex['text'] for ex in val_dataset], enc)

#1 获取特殊文本结束token的 ID  
#2 在每个故事后追加 EOT token  
#3 使用 uint16 来节省空间  
```

最后，一旦我们有了 token 化的 `train_ids` 和 `val_ids` 数组，我们需要将它们保存到磁盘。对于大型数据集，在训练期间将整个文件读入内存是不高效的。更好的方法是通过内存映射文件（memmap）。

内存映射文件允许我们将磁盘上的文件访问为程序内存的一部分。操作系统在后台处理将数据从磁盘加载到 RAM 的过程，按需进行。这对于只需要每次加载小批量数据的训练脚本来说非常高效。`write_memmap` 函数处理这个过程。我们还保存一个包含 `vocab_size` 的 meta.json 文件，以便训练脚本可以轻松访问它。

##### 清单 6.5 使用 `memmap` 和元数据保存数据

```python
def write_memmap(path: str, tokens: np.ndarray):
    """Writes a numpy array to a memory-mapped file."""
    # Shape is a tuple, so tokens.size, must be inside one
    arr = np.memmap(path, dtype=np.uint16, mode="w+", shape=(tokens.size,))  #1
    arr[:] = tokens
    arr.flush() #2

# Inside main():
# 5. Write the tokenized data to binary files
write_memmap(os.path.join(OUTPUT_DIR, "train.bin"), train_ids)
write_memmap(os.path.join(OUTPUT_DIR, "val.bin"), val_ids)

# 6. Save metadata
meta = {"vocab_size": vocab_size}
with open(os.path.join(OUTPUT_DIR, "meta.json"), "w") as f:
    json.dump(meta, f)  #3
print(f"\nPreparation complete. Data is saved in '{OUTPUT_DIR}'")

#1 创建并以写入模式打开内存映射文件  
#2 确保所有数据从内存缓冲区写入磁盘  
#3 保存训练脚本的词汇表大小  
```

所有组件都已准备就绪，我们可以从终端运行脚本：`python` `prepare.py`。该脚本将下载数据集，对其进行处理，并创建一个新目录 `data/tinystories_tokenized/`，其中包含三个文件：`train.bin`、`val.bin` 和 `meta.json`。这些文件包含我们开始训练所需的一切。


我们拥有一个干净、经过 token 化的数据集，存储在高效的格式中，准备输入到我们的模型中。接下来，我们可以继续组装完整的 `MiniDeepSeek` 架构。

## 6.2 组装 MiniDeepSeek 模型


现在构建 `model.py` 脚本，把前几章的架构理论落到一个可运行的 PyTorch `nn.Module` 上。这个脚本把 MLA、解耦 RoPE、MoE 和 MTP 集成为一个完整架构。先从模型文件所需的导入开始。

##### Listing 6.6 `model.py` 的导入

```python
import math
from dataclasses import dataclass
from typing import Optional, Tuple
import torch
import torch.nn as nn
from torch.nn import functional as F

```

接下来定义 `ModelArgs` 数据类。模型架构有大量超参数，用数据类统一管理是常见做法。与其向构造函数传递十几个参数，不如传递一个组织良好的配置对象。这样代码更清晰，也便于定义不同规模的模型，后面在 `train.py` 中就是这么做的。

##### 表 6.7 `ModelArgs` 配置数据类

```python
@dataclass
class ModelArgs:
    # Architecture
    d_model: int = 512
    n_layers: int = 8
    vocab_size: int = 50257 # Placeholder for tiktoken 'gpt2'
    # Attention (MLA)
    num_heads: int = 8
    d_latent: int = 128
    d_rope: int = 32
    # MoE
    moe_n_routed_experts: int = 8
    moe_n_shared_experts: int = 1
    moe_top_k: int = 2
    moe_routed_hidden: int = 512
    # MTP
    n_mtp_modules: int = 1
    # General
    dropout: float = 0.1
    max_seq_len: int = 1024
```
### 6.2.1 构建组件：RoPE、MLA、MoE 和 MTP

配置定义后，我们可以构建架构的核心模块。我们将从内到外构建模型，首先构建 RoPE、注意力和 MoE 层的专用辅助类，然后再将它们组装成最终的 `TransformerBlock`。

我们的第一个组件是 `RotaryPositionalEncoding` 模块。正如你在第 3 章中学习到的，RoPE 通过旋转查询和键向量中的维度对来注入位置信息。这个辅助类预先计算必要的旋转频率（*θ*），并使用复数乘法高效地应用这些旋转。一个关键更新是加入了 `position_offset` 参数，用于在缓存推理中应用位置编码——此时一次只处理一个新 token。

##### 表 6.8 `RotaryPositionalEncoding` 辅助模块

```python
class RotaryPositionalEncoding(nn.Module):
    def __init__(self, d_head: int, max_seq_len: int = 2048):
        super().__init__()
        self.d_head = d_head
        theta = 1.0 / (10000 ** (torch.arange(0, d_head, 2).float() / d_head))  #1
        self.register_buffer('theta', theta)       
        positions = torch.arange(max_seq_len)
        freqs = torch.outer(positions, self.theta)
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  #2
        self.register_buffer('freqs_cis', freqs_cis, persistent=False)

    def forward(self, x: torch.Tensor, position_offset: int = 0):  #3
        seq_len = x.shape[2]
        x_complex = torch.view_as_complex (x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_cis_slice = self.freqs_cis[position_offset : position_offset + seq_len]  #4
        freqs_cis = freqs_cis_slice.unsqueeze(0).unsqueeze(0)
        x_rotated = x_complex * freqs_cis  #5
        x_out = torch.view_as_real(x_rotated).flatten(3)
        return x_out.type_as(x)

#1 计算每个维度对的基频  
#2 将旋转矩阵预先计算为复数  
#3 前向传递现在接受一个 position_offset。  
#4 对当前位置的预计算频率进行切片  
#5 通过复数乘法应用旋转  
```

接下来，我们实现 `DeepSeekAttention` 模块。该类是我们第三章设计的完整解耦 MLA+RoPE 架构的直接翻译。它包含两条并行路径：内容路径使用纯 MLA 以提高缓存效率；位置路径将 RoPE 应用于专门的投影。


`__init__` 方法为两个路径设置必要的权重矩阵。前向方法整合了解耦 MLA+RoPE 逻辑。现在它接受一个 `past_kv` 参数，该参数将保存推理过程中前一步的缓存张量。它根据缓存长度计算 `position_offset`，确保 RoPE 对新 token 应用正确的旋转。该模块将两个路径的输出相加以获得最终的注意力分数，然后返回最终的上下文向量和更新的缓存。

##### 列表 6.9 `DeepSeekAttention` 模块

```python
class DeepSeekAttention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        # ... (attribute initializations) …
        self.d_rope = args.d_rope
        # Content Path
        self.W_q_content = nn.Linear(
                    args.d_model, args.d_model, bias=False)  #1
        self.W_dkv_content = nn.Linear(
                    args.d_model, args.d_latent, bias=False)  #1
        self.W_uk_content = nn.Linear(
                    args.d_latent, args.d_model, bias=False)  #1
        self.W_uv_content = nn.Linear(
                    args.d_latent, args.d_model, bias=False)  #1
        # Position Path
        self.W_k_pos = nn.Linear(
                    args.d_model, args.d_rope * args.num_heads, bias=False)  #2
        self.W_q_pos = nn.Linear(
                    args.d_model, args.d_rope * args.num_heads, bias=False)  #2
        self.rope = RotaryPositionalEncoding(args.d_rope, max_seq_len=args.max_seq_len)  #3

        # Output Projection
        self.W_o = nn.Linear(args.d_model, args.d_model, bias=False)
        self.dropout = nn.Dropout(args.dropout)

#1 缓存高效内容路径的投影矩阵  
#2 位置路径的专门投影矩阵  
#3 实例化我们的 RoPE 辅助模块  
```

现在我们将为 `DeepSeekAttention` 构建一个 `forward` 方法，该方法处理训练和缓存推理的完整解耦逻辑。在推理期间（当 `past_kv` 被提供时），它计算位置偏移量，并将新计算的潜向量 (`c_kv_new` 和 `k_r_new`) 正确地追加到先前步骤的缓存张量中。它分别计算内容和位置分数，然后将它们相加。最后，它返回输出和包含更新潜向量的 `new_cache`，以供下一代步骤使用。

##### 列表 6.10 `DeepSeekAttention` 的 `forward` 方法

```python
def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, 
                past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, 
                position_offset: int = 0):
        B, S, D = x.shape
        past_len = past_kv[0].shape[1] if past_kv is not None else 0

        # --- Path A: Content Path —
        q_c = self.W_q_content(x).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        c_kv_new = self.W_dkv_content(x)  #1
        c_kv = torch.cat([past_kv[0], c_kv_new], dim=1) if past_kv else c_kv_new  #2
        k_c = self.W_uk_content(c_kv).view(B, past_len + S, ...).transpose(1, 2)
        v_c = self.W_uv_content(c_kv).view(B, past_len + S, ...).transpose(1, 2)
        # --- Path B: Position Path —
        k_r_unrotated = self.W_k_pos(x).view(B, S, self.num_heads, self.d_rope).transpose(1, 2)
        q_r_unrotated = self.W_q_pos(x).view(B, S, self.num_heads, self.d_rope).transpose(1, 2)
        k_r_new = self.rope(k_r_unrotated, position_offset=position_offset) #3
        q_r = self.rope(q_r_unrotated, position_offset=position_offset)
        k_r = torch.cat([past_kv[1], k_r_new], dim=2) if past_kv else k_r_new  #4
        # --- Combining Paths —
        content_scores = (q_c @ k_c.transpose(-2,-1)) / math.sqrt(self.d_head)
        position_scores = (q_r @ k_r.transpose(-2,-1)) / math.sqrt(self.d_rope)
        attn_scores = content_scores + position_scores
        # ... (softmax, dropout, output projection) ...        
        output = self.W_o(context_vector)
        new_cache = (c_kv, k_r)          #5
        return output, new_cache

#1 计算内容路径的新潜向量  
#2 将新潜向量追加到过去的内容缓存  
#3 对新键应用正确的偏移量进行 RoPE  
#4 将新旋转键追加到过去的位缓存  
#5 返回用于下一代步骤的新更新缓存  
```

接下来是 `DeepSeekMoE` 模块。该类实现了我们在第 4 章中开发的全部逻辑，包括细粒度路由专家、共享通用专家以及无辅助损失的负载均衡机制。（注意：MTP 模块实例化一个 `TransformerBlock`，一旦所有子组件就位，我们将在列表 6.15 中定义它。）

`ExpertFFN` 是一个简单的两层 MLP（多层感知器），作为我们路由专家和共享专家的构建模块。主要的 `DeepSeekMoE` 类包含这些专家的列表，将它们分离为 `routed_experts` 和 `shared_experts`，并定义了作为我们路由器的门（一个线性层）。

##### 表 6.11 `ExpertFFN` 和 `DeepSeekMoE` `__init__` 方法

```python
class ExpertFFN(nn.Module):
    def __init__(self, d_model: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))
class DeepSeekMoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_routed = args.moe_n_routed_experts
        self.top_k = args.moe_top_k
        self.routed_experts = nn.ModuleList([
            ExpertFFN(args.d_model, args.moe_routed_hidden, args.dropout)   #1
            for _ in range(self.n_routed)
        ])
        self.shared_experts = nn.ModuleList([
            ExpertFFN(args.d_model, args.moe_routed_hidden, args.dropout)   #2
            for _ in range(args.moe_n_shared_experts)
        ])
        self.gate = nn.Linear(args.d_model, self.n_routed, bias=False)   #3
        self.register_buffer("bias", torch.zeros(self.n_routed))   #4
        self.bias_lr = 0.01

#1 大量的专用、稀疏激活的专家  
#2 少量的通才专家，对所有 token 密集  
#3 可学习的路由器，计算专家分数  
#4 非可训练的动态负载均衡偏差缓存  
```

我们的 `DeepSeekMoE` 模块的 `forward` 方法首先进行路由和调度 token。每个 token 通过 `shared_experts` 获取基线输出。同时，门计算 `routed_experts` 的路由 logits。当前偏差项被加到这些 logits 上以影响 top-*k* 选择，一个 `softmax` 函数将所选专家的分数转换为门权重。最后，一个高效的稀疏调度循环计算来自路由专家的加权输出。

##### 表 6.12 `DeepSeekMoE` 的 `forward` 方法（路由和调度）

```python
def forward(self, x: torch.Tensor):
        B, S, D = x.shape
        x_flat = x.reshape(-1, D)        
        # Shared expert path (dense)
        shared_out = torch.zeros_like(x)
        for exp in self.shared_experts: shared_out += exp(x)        
        # --- Routed expert path (sparse) —
        router_logits = self.gate(x_flat)  #1
        router_logits_with_bias = router_logits + self.bias.to(router_logits.dtype)  #2
        top_k_logits, top_k_indices = torch.topk(router_logits_with_bias, self.top_k, dim=-1)
        gates = F.softmax(
                    top_k_logits, dim=-1, dtype=torch.float).type_as(x)  #3
        routed_out_flat = torch.zeros_like(x_flat) #3
        for i in range(self.n_routed):  #3
            mask = (top_k_indices == i) #3
            row_idx, which_k = torch.where(mask)
            if row_idx.numel() == 0:
                continue
            w = gates[row_idx, which_k].unsqueeze(-1)
            exp_in = x_flat[row_idx]
            exp_out = self.routed_experts[i](exp_in)
            routed_out_flat.index_add_(0, row_idx, exp_out * w)   # ... (bias
                update and final output comes next)

#1 self.gate（单数）是线性路由层。  
#2 在 top-k 选择之前将动态偏差应用于路由 logits。  
#3 批量高效地将 token 分派到其选定的专家。  
```

在主路由完成后，`forward` 方法在训练期间执行一项最终且至关重要的任务：更新下一次迭代的动态偏差。整个代码块被包裹在 `if self.training:` 中，因此在推理期间会被忽略，而 `torch.no_grad()` 确保这些操作不会影响模型的梯度。这种分离是损失无关方法的关键。最终输出是共享专家输出和路由专家输出的总和。

##### 列表 6.13 `DeepSeekMoE` 的 `forward` 方法（偏差更新和输出）

```python
# ... (sparse dispatch logic from previous listing) ...
        if self.training: #A #1
            with torch.no_grad():  #2
                avg_load = x_flat.size(0) * self.top_k / self.n_routed
                counts = torch.bincount(top_k_indices.flatten(), minlength=self.n_routed)
                violation = (avg_load - counts) / (avg_load + 1e-6)
                self.bias.add_(self.bias_lr * torch.tanh(violation))  #3

        routed_out = routed_out_flat.view(B, S, D)
        return shared_out + routed_out

#1 该代码块仅在训练期间运行以更新偏差。  
#2 偏差更新不会跟踪梯度。  
#3 根据当前批次的负载不平衡调整偏差。  
```

最后一个架构组件是 `MTPModule`。如第 5 章所见，该模块将因果链预测再向前推进一步。我们的实现是一个简化版本，以便于理解。它包含一个投影层，用于将先前的隐藏状态与下一个词的嵌入进行合并，并且包含一个专用的 `TransformerBlock`（如列表 6.15 所述），用于处理这些合并信息，并为下一个 MTP 步骤生成一个精细的隐藏状态。

##### 列表 6.14 因果 `MTPModule`

```python
class MTPModule(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.projection = nn.Linear(args.d_model * 2, args.d_model, bias=False) #1
        self.block = TransformerBlock(args)  #2
    def forward(self, h_prev, next_token_embeds):
        x = torch.cat([h_prev, next_token_embeds], dim=-1)
        x = self.projection(x)
        B, S, D = x.shape
        # Create a causal mask for this step
        mask = torch.triu(torch.ones(S, S, device=x.device, dtype=torch.bool), diagonal=1)
        attn_mask = torch.zeros(S, S, device=x.device).masked_fill(mask, float('-inf'))
        # We don't use KV cache inside MTP during training
        h_k, _ = self.block(x, attn_mask=attn_mask.unsqueeze(0).unsqueeze(0))  #3
        return h_k

#1 投影拼接的隐藏状态和嵌入  
#2 每个 MTP 模块都包含其自身的完整 `TransformerBlock`。  
#3 处理输入以生成下一个隐藏状态  
```

所有专用组件定义完毕后，就可以把它们组装成标准的 `TransformerBlock`。该类遵循熟悉的 prenorm 架构：在主要操作（注意力或前馈）之前先做归一化，之后再加上残差连接。

`forward` 方法至关重要，它协调整个数据流，并将 `past_kv` 缓存和 `position_offset` 传给 `DeepSeekAttention` 模块。这确保了我们的 KV 缓存在推理过程中能够正确工作。注意力块的输出会加回到输入（第一个残差连接），并且对 `DeepSeekMoE` 前馈层重复相同的过程。

##### 列表 6.15 `TransformerBlock` 模块

```python
class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        # Use LayerNorm for simplicity, though DeepSeek uses RMSNorm
        self.norm1 = nn.LayerNorm(args.d_model)  #1
        self.attention = DeepSeekAttention(args)
        self.norm2 = nn.LayerNorm(args.d_model)  #2
        self.feed_forward = DeepSeekMoE(args)
    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, 
                past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, 
                position_offset: int = 0):
        # Attention block with residual connection
        h, new_cache = self.attention(self.norm1(x), attn_mask, past_kv, position_offset)  #3
        x = x + h
        # Feed-forward block with residual connection
        x = x + self.feed_forward(self.norm2(x))  #4
        return x, new_cache

#1 注意力预处理归一化层  
#2 前馈预处理归一化层  
#3 将缓存和偏移量传递给注意力模块  
#4 MoE 层的输出被添加到残差路径上。  
```
### 6.2.2 最终架构：MiniDeepSeek


我们现在已经到达了架构的顶层：`MiniDeepSeek` 类。这个类作为主要容器，协调我们刚刚构建的所有组件。它的 `__init__` 方法负责创建模型的核心部分：

- 一个共享的 token 嵌入层（`embed`）
- 一个 `TransformerBlock` 堆栈，构成模型的主要主体，即“主干”
- 一个最终的归一化层（`norm_f`）
- 一个共享的输出层（`lm_head`），将最终的隐藏状态投影为词汇对数几率
- 一个用于训练期间 MTP 的 `MTPModule` 链

##### 表 6.16 初始化 `MiniDeepSeek` 模型

```python
class MiniDeepSeek(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        # Core model components
        self.embed = nn.Embedding(args.vocab_size, args.d_model)  #1
        self.blocks = nn.ModuleList([TransformerBlock(args) for _ in range(args.n_layers)])  #2
        self.norm_f = nn.LayerNorm(args.d_model)
        self.lm_head = nn.Linear(args.d_model, args.vocab_size, bias=False)  #3
        # Multi-Token Prediction chain
        self.mtp_modules = nn.ModuleList([MTPModule(args) for _ in range(args.n_mtp_modules)])  #4
    def causal_mask(self, S: int, device) -> torch.Tensor:   #5
       mask = torch.triu(torch.ones(S, S, device=device, dtype=torch.bool), diagonal=1)
       return torch.zeros(S, S, device=device).masked_fill(mask, float('-inf'))

#1 token 嵌入层  
#2 N 个 TransformerBlocks 堆叠  
#3 最终输出层以产生对数几率  
#4 MTP 模块的顺序链  
#5 辅助函数，用于构建加性因果掩码（对角线以上为负无穷，其余位置为0），用于注意力分数  
```
#### 推理路径

我们的 `MiniDeepSeek` 模型的 `forward` 方法明确区分了训练和推理两种主要操作模式，这在代码中表现得非常清晰。该方法使用了一个简单但有效的条件：`targets` 是否为 `None`。在训练过程中，我们会始终提供目标（正确的下一个 token），以计算损失。在推理过程中，我们不会提供，这会通知模型使用其优化的 KV 缓存路径。

首先检查推理路径。该逻辑旨在文本生成过程中实现最大效率。它根据 `past_kv_cache` 的长度正确计算 `position_offset`，并将此信息传递给每个 `TransformerBlock` 中的 RoPE 模块。这确保了即使我们只处理一个新 token，其位置编码也相对于其在完整序列中的绝对位置被正确计算。在处理完所有块后，它仅计算最后一个 token 的对数概率，避免了不必要的计算。

##### 列表 6.17 `forward` 方法的推理路径

```python
def forward(self, input_ids: torch.Tensor, targets: Optional[torch.Tensor] = None, 
                mtp_weight: float = 0.1, past_kv_cache: Optional[list] = None):
        B, S = input_ids.shape
        x = self.embed(input_ids)
        # --- Inference Path (with KV Cache) —
        if targets is None:
            position_offset = past_kv_cache[0][0].shape[1] if past_kv_cache else 0  #1
            # Create a mask for the new token(s)
            mask = self.causal_mask(S + position_offset, x.device)[position_offset:, :]
            mask = mask.unsqueeze(0).unsqueeze(0)
            new_kv_cache = []
            for i, blk in enumerate(self.blocks):
                layer_past_kv = past_kv_cache[i] if past_kv_cache else None  #2
                x, new_cache = blk(x, attn_mask=mask, past_kv=layer_past_kv, position_offset=position_offset)
                new_kv_cache.append(new_cache)  #3
            x = self.norm_f(x)
            logits = self.lm_head(x[:, [-1], :])  #4
            return logits, new_kv_cache
        # ... (Training Path comes next) ...

#1 根据 cache 大小计算 RoPE 的起始位置  
#2 获取当前层的 cache  
#3 从每个块收集更新的 cache  
#4 仅计算最后一个词的 logits 以节省计算量  
```
#### 训练路径

当提供目标时，模型执行其训练路径。这里逻辑不同。我们不使用 KV 缓存，因为我们一次性处理整个输入序列。输入 `x` 通过 `TransformerBlock` 的主堆栈生成初始隐藏状态集 `h_main`。从这些状态中，我们计算主要的下一个词预测 logits 和主损失（`loss_main`）。

这就是 MTP 链发挥作用的地方。模型进入一个循环，遍历每个 `MTPModule`。在每一步 `k`，它使用前一步的隐藏状态（`h_prev`）和未来词的真实嵌入来预测序列中的第 `k` + 1 个 token。计算每个 MTP 头的损失，并加到 `total_loss` 中，乘以 `mtp_weight`。这个组合损失提供了丰富的、多方面的梯度信号，帮助模型学习规划和预测。

##### 表 6.18 `forward` 方法的训练路径

```python
# ... (Inference Path from previous listing) ...
        # --- Training Path (with MTP) —
        mask = self.causal_mask(S, x.device).unsqueeze(0).unsqueeze(0)  #1
        for blk in self.blocks:
            x, _ = blk(x, attn_mask=mask) # KV cache is ignored here
        h_main = self.norm_f(x)
        logits_main = self.lm_head(h_main)
        # Standard next-token prediction loss
        loss_main = F.cross_entropy(...)
        total_loss = loss_main
        # MTP causal chain
        h_prev = h_main
        for k, mtp_block in enumerate(self.mtp_modules, start=1):  #2
            if S <= k + 1: break # Cannot predict beyond sequence
            # Slice inputs for the k-th prediction depth
            h_prev_shifted = h_prev[:, :-(k+1), :]
            next_tokens_embed = self.embed(input_ids[:, k:-1])
            h_k = mtp_block(h_prev_shifted, next_tokens_embed)  #3
            logits_k = self.lm_head(self.norm_f(h_k))
            # Calculate loss for this MTP head
            loss_k = F.cross_entropy(...)
            total_loss += mtp_weight * loss_k  #4
        return {"logits": logits_main, "loss": total_loss}  #5

#1 全序列的标准因果掩码  
#2 遍历每个 MTP 头以预测更远的未来  
#3 核心因果步骤：使用前一个状态来预测下一个状态。  
#4 将加权 MTP 损失添加到 total_loss 中  
#5 返回用于反向传播的最终组合损失  
```

训练路径定义完成后，我们的 `MiniDeepSeek` 类已完整。我们将 DeepSeek 架构实现为一个功能性的 PyTorch 模块。`forward` 方法处理快速、缓存的推理和多信号训练过程（使用 MTP），根据是否提供目标在两者之间切换。

注意  本书 GitHub 仓库中的完整、可执行 model.py 文件包含本节的所有代码列表，以及一个小的 `if __name__ == '__main__':` 块。该块允许你直接运行文件（`python model.py`）进行简单检查。它实例化模型的小版本，并通过训练和推理的 `forward` 过程运行一个虚拟张量，打印输出形状并确认 KV 缓存是否正确更新。我们鼓励你探索这个测试块：运行它并观察输出形状的变化，是了解数据如何在架构中流动并确认 KV 缓存按预期更新的绝佳方式。

现在模型已完全定义，进入下一步：构建训练它的脚本。

## 6.3 训练流程：使模型“活”起来


模型文件`model.py`已定义，数据集由`prepare.py`创建，现在我们可以编写`train.py`了。这个脚本加载数据，初始化我们的`MiniDeepSeek`模型，并运行优化循环，让模型学会预测下一个 token。

### 6.3.1 配置和系统设置


我们首先导入必要的库并设置训练配置。脚本的上半部分定义了从硬件设置到训练超参数的所有内容。我们启用了 PyTorch 的 `autocast` 进行自动混合精度训练：它结合使用 `bfloat16` 或 `float16` 以及全 `float32` 精度来加速计算并减少内存使用，同时不牺牲数值稳定性。


注意  值得精确说明自动混合精度是如何分配工作的。权重的主副本保持在 32 位浮点数（FP32）中，优化器更新这个 FP32 副本。在每个步骤中，`autocast` 以 `bfloat16`（或 `float16`）的速度和较低内存运行前向传递（以及反向传递中矩阵乘法密集的部分），而数值敏感的操作（如归约、softmax 和损失）保持在 FP32。梯度随后反向传播，并更新 FP32 主权重，在需要的地方保留精度，而大部分计算以 16 位速度运行。

我们还定义了关键的训练参数，如 `batch_size`、`max_iters` 以及我们 `AdamW` 优化器的设置。

##### 表 6.19 train.py 中的导入和配置

```python
import os
import json
import time
from contextlib import nullcontext
import math
import numpy as np
import torch
from model import MiniDeepSeek, ModelArgs  #1
# --- Configuration ---
# System
device = 'cuda' if torch.cuda.is_available() else 'cpu'  #2
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'

pt_dtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, ' float16': torch.float16}[dtype]
ctx = torch.amp.autocast(device_type=device.split(':')[0], dtype=pt_dtype) if 'cuda' in device else nullcontext()  #3
# Training
out_dir = 'out'
ata_dir = 'data/tinystories_tokenized'
max_iters = 5000
eval_interval = 250
log_interval = 20
eval_iters= 100
batch_size = 24
block_size = 256
# AdamW Optimizer
learning_rate = 3e-4  #4
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95

#1 导入完整的模型和配置类  
#2 如果可用，自动选择 GPU  
#3 设置自动混合精度训练的上下文  
#4 优化器的峰值学习率  
```
### 6.3.2 加载数据和调度学习率

在开始主训练循环之前，我们需要两个关键的辅助函数。第一个是 `get_batch`。该函数为单个训练步骤加载一批数据。它打开指定分割（`'train'` 或 `'val'`）的内存映射 .bin 文件，随机选择 `batch_size` 个起始位置，并切出相应的输入序列 (`x`) 和目标序列 (`y`)。`pin_memory` 是一种性能优化，能够实现从 CPU 的 RAM 到 GPU 的 VRAM 更快的数据传输。

##### 清单 6.20 `get_batch` 数据加载函数

```python
def get_batch(split: str):
    data = np.memmap(os.path.join(data_dir, f'{split}.bin'), dtype=np.uint16, mode='r')  #1
    ix = torch.randint(len(data) - block_size, (batch_size,))  #2
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])



y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])  #3
    if 'cuda' in device:
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        return x, y

#1 打开给定分割的内存映射数据文件  
#2 为批次的每个序列选择随机起始索引  
#3 通过将输入 x 向后移动一个token来创建目标序列 y  
```

第二个辅助函数 `get_lr` 实现了一个学习率调度器。训练过程中通常不使用固定的学习率，改变学习率是常见做法。我们的调度器实现了一个带有预热策略的余弦衰减，这是训练 Transformer 的一种非常有效且流行的选择。

该过程分为三个阶段：

1.  *预热*  —在最初的 `warmup_iters` 步中，学习率从 0 线性增加到其峰值。这有助于在训练初期稳定模型，此时权重仍然是随机的。
2.  *余弦衰减*  —预热后，学习率逐渐按照余弦曲线下降。这允许模型在初期进行较大的更新，并在接近良好解时用较小的更新来微调其参数。
3.  *最终冷却*  —学习率在训练剩余过程中衰减到一个小的最小值（`min_lr`）。

##### 表 6.21 学习率调度函数

```python
def get_lr(it):
    # 1) Linear warmup for warmup_iters steps
    warmup_iters = 200

    if it < warmup_iters:
        return learning_rate * it / warmup_iters  #1
    # 2) If it > lr_decay_iters, return min_lr
    lr_decay_iters = max_iters
    min_lr = learning_rate / 10
    if it > lr_decay_iters:
        return min_lr  #2
    # 3) In between, use cosine decay
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) #3
    return min_lr + coeff * (learning_rate - min_lr)

#1 在预热阶段线性增加学习率  
#2 在衰减阶段后返回一个小的恒定学习率  
#3 计算余弦衰减乘数  
```

关于 `min_lr` 分支的说明：当 `lr_decay_iters = max_iters` 时，训练循环在超过 `lr_decay_iters` 之前就会退出，因此 `if it > lr_decay_iters: return min_lr` 分支在正常操作中更像是一个防御性保护措施而不是循环会触达的路径。它确保如果后来将 `max_iters` 扩展到 `lr_decay_iters` 之后，`get_lr` 仍然保持良好定义：例如，从检查点恢复并在冷却速率下进行几轮额外的微调时。如果你希望冷却阶段在主要训练期间运行，请将 `lr_decay_iters` 设置为大约 `0.9 * max_iters`。

### 6.3.3 主要训练脚本

现在我们来到脚本的主要执行块。在这里，我们协调所有组件：初始化模型、设置优化器，并运行 `max_iters` 轮的训练循环。


首先，我们从之前创建的 meta.json 文件中加载 `vocab_size`。然后，我们使用 `ModelArgs` 数据类为我们的模型定义特定的配置。对于本次训练，我们构建一个约 1.3 亿参数的“旗舰”模型。这个规模足以从 TinyStories 数据集中学到有意义的模式，同时仍能在高端消费级 GPU（如 RTX 4090）上训练。我们使用这些参数实例化 `MiniDeepSeek` 模型，并将其移动到配置的设备（例如 GPU）上。

##### 表 6.22 模型初始化

```python
if __name__ == '__main__':
    os.makedirs(out_dir, exist_ok=True)
    # 1. Load Metadata and Initialize Model
    meta_path = os.path.join(data_dir, 'meta.json')
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    vocab_size = meta['vocab_size']  #1
    # "FLAGSHIP" CONFIGURATION (~130M parameters)
    model_args = ModelArgs(
        d_model=768,
        n_layers=12,
        num_heads=12,
        # ... other parameters from train.py …
        vocab_size=vocab_size,
        max_seq_len=block_size
    )   #2
    model = MiniDeepSeek(model_args)
    model.to(device)
    # Print parameter count
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel initialized with {total_params/1e6:.2f}M parameters")
    # 2. Setup Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, 
        weight_decay=weight_decay, betas=(beta1, beta2))  #3

#1 从数据准备步骤加载词汇表大小  
#2 为本次训练定义特定架构  
#3 使用模型的参数初始化 AdamW 优化器  
```

脚本的核心是主要的训练循环，该循环从 0 迭代到 `max_iters`。在这个循环内部，按顺序执行了几个关键操作。

首先，我们从 `get_lr` 调度器中获取当前的学习率并更新优化器。接下来是主要的训练步骤：我们获取一批训练数据，并在混合精度上下文 `autocast` 中通过调用我们的模型执行前向传递。因为我们提供了目标 (`Y`)，模型执行其训练路径，计算组合主损失和 MTP 损失。然后使用该损失执行反向传递 (`loss.backward`)，计算梯度，以及 `optimizer.step`，更新模型的权重。

周期性地（每 `eval_interval` 步），我们会暂停训练，以在验证集上评估模型的性能。我们将模型切换到评估模式（`model.eval`），并在 `torch.no_grad` 上下文中禁用梯度计算，计算多个批次验证数据的平均损失。这提供了一个无偏的指标，用于衡量我们的模型泛化能力。

##### 表 6.23 训练和评估循环

```python
# 3. Training Loop
t0 = time.time()
best_val_loss = float('inf')
for iter_num in range(max_iters):
    # Update learning rate
    lr = get_lr(iter_num)
    for param_group in optimizer.param_groups: param_group['lr'] = lr
    # --- Training Step —
    model.train() #1
    X, Y = get_batch('train')
    with ctx:
        outputs = model(X, targets=Y)  #2
        loss = outputs['loss']
    optimizer.zero_grad(set_to_none=True)
    loss.backward()  #3
    optimizer.step()
    # --- Evaluation Step ---
    if iter_num % eval_interval == 0 and iter_num > 0:
        model.eval()  #4
        losses = torch.zeros(eval_iters)
        with torch.no_grad():  #5
            for k in range(eval_iters):
                X, Y = get_batch('val')
                with ctx:
                    outputs = model(X, targets=Y)
                    losses[k] = outputs['loss'].item()
        val_loss = losses.mean()
        print(f"iter {iter_num}: validation loss {val_loss:.4f}")
        # ... (checkpointing logic comes next) …

#1 将模型设置为训练模式  
#2 前向传播并传入目标以获取组合损失  
#3 反向传播以计算梯度  
#4 将模型设置为评估模式（禁用 dropout 等）  
#5 禁用梯度计算以提高效率  
```

我们训练循环的最后一部分是检查点保存。在长时间的训练过程中定期保存进度至关重要。如果进程被中断，我们可以从上次保存的检查点恢复，而不是从头开始。

我们的脚本实现了两种检查点保存策略。首先，每次我们运行评估并且当前的 `val_loss` 低于迄今为止看到的 `best_val_loss` 时，我们会保存一个检查点为 `best_ckpt.pt`。这确保了我们始终拥有一份表现最佳模型的副本。其次，我们无论验证损失如何，都会定期保存检查点（例如每 500 次迭代）。这个安全措施提供了定期的备份。每个检查点都是一个字典，其中不仅包含模型的权重（`model.state_dict`），还包含优化器的状态和 `ModelArgs`，这些对于正确地恢复训练或稍后加载模型进行推理至关重要。

##### 表 6.24 检查点保存逻辑

```python
# ... (evaluation logic from previous listing) …
        # --- Checkpointing ---
        checkpoint = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'model_args': model_args,
            'iter_num': iter_num,
            'val_loss': val_loss.item(),
        }  #1
        # 1. Save the best model so far
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(f"New best val loss. Saving best checkpoint...")
            torch.save(checkpoint, os.path.join(out_dir, 'best_ckpt.pt'))  #2
        # 2. Save a periodic checkpoint
        save_interval = 500
        if iter_num % save_interval == 0 and iter_num > 0:
            print(f"Saving periodic checkpoint...")
            torch.save(checkpoint, os.path.join(out_dir, f'ckpt_iter_{iter_num}.pt'))  #3

#1 将模型、优化器和元数据打包成一个字典  
#2 如果验证损失改善，则覆盖“最佳”检查点  
#3 在固定间隔保存新的检查点文件  
```

随着 `train.py` 脚本的组装完成，我们拥有了创建我们语言模型的完整流程。从终端运行此脚本：

python train.py

它初始化 `MiniDeepSeek` 模型，加载 TinyStories 数据，并开始训练。你会看到定期打印的日志消息，显示训练损失减少以及每次评估间隔时计算的验证损失。完成 `max_iters` 后，输出目录将包含训练模型的最终检查点。

## 6.4 规模的引擎：理解 DualPipe 并行性


我们已成功构建并配置了一个完整的流程，在单个 GPU 上训练我们的`MiniDeepSeek`模型。然而，`train.py`脚本只是更大谜题中的一小部分。真正的 DeepSeek-V3 是在一个由超过 2,000 个 GPU 组成的巨大集群上训练的，这一成就得益于一种复杂的训练策略，称为 *DualPipe 并行*。

在深入这种高级技术之前，先回顾一下深度学习并行计算的核心思想。在本节中，我们将探讨将大型语言模型的训练工作负载分配到多个 GPU 上的基本策略。这促成了 DualPipe 等系统成为可能的技术创新。

本质上，并行计算使用多个处理器（在我们的案例中是 GPU）同时解决单个更大的问题，从而更快地完成。训练一个巨大的语言模型非常缓慢。在单个 GPU 上处理数万亿个 token 可能需要数月甚至数年。扩展的核心问题是，“如何利用更多硬件来加快训练速度？”如图 6.2 所示，深度学习中的并行计算可以大致分为两大主要类别，每种类别解决不同的问题。数据并行通过分割数据来加速训练，模型并行通过分割模型来绕过内存限制。在现代 LLM 训练中，这些不是非此即彼的选择，而是互补技术的结合，以同时克服时间和硬件的双重限制。

![figure](images/017/002-CH06_F02_Dandekar.png)

##### 图 6.2 深度学习中的两种主要并行计算类型

在讨论使用多个 GPU 之前，你需要理解一项有助于充分发挥单个 GPU 潜力的关键技术：*梯度累积*。这个概念是理解数据并行和模型并行的先决条件，因为它引入了内存限制的核心问题，并提供了一种基于软件的解决方案。

### 6.4.1 标准训练循环及其内存限制

为了理解为什么需要梯度累积这样的技术，先回顾典型训练循环中单个权重更新的标准流程。我们的目标是通过调整其内部参数（权重和偏差）来最小化模型的误差（损失）。

单个步骤的过程如下：

1.  *获取小批量*  *—* 我们选择一小组训练样本（例如，32 张图像或文本序列）及其对应的标签。我们使用小批量而不是单个样本，因为仅从单个样本中获得的梯度可能具有噪声且具有误导性。
2.  *前向传播*  *—* 我们将整个小批量通过模型以获得一组预测。
3.  *计算损失*  *—* 我们将模型的预测与真实标签进行比较。损失函数对小批量中的所有样本的“错误性”进行平均。
4.  *反向传播*  *—* 这是学习的核心。调用 `loss.backward` 计算损失相对于模型中每个权重的梯度。这个梯度表示移动权重以减少该特定小批次的损失的最好方向。
5.  *更新权重*  *—* 优化器（`optimizer.step`）采用这些计算出的梯度，并将模型的所有权重稍微调整到正确的方向。
6.  *清零梯度*  *—* 我们清除旧的梯度（`optimizer.zero_grad`），以免它们干扰下一小批次的计算。

这个循环——前向传播、反向传播、更新、清零——会重复数千次小批次。这个过程运行得很好，但它有一个严格的物理限制：整个小批次必须适合 GPU 的内存（VRAM）。

现代模型非常庞大，它们的输入也可能消耗大量内存。单张高分辨率图像或长文本序列可能需要大量 VRAM。此外，为了获得稳定且准确的梯度，通常建议使用非常大的批次大小：256、512，甚至数千个样本。如果你有一个内存有限的 GPU，并尝试使用过大的批次大小，你会得到 CUDA“内存不足”的错误。

这引出了梯度累积解决的核心问题：如何在不需要一次性处理所有内容的大量 VRAM 的情况下，获得大批次大小的优势（更稳定、平均的梯度）？

解决方案在于一个简单但强大的洞察。无论我们是一次计算大批量的梯度还是计算该大批量较小“块”的梯度并将它们相加后再进行一次更新步骤，最终的权重更新在数学上是等价的。这就是梯度累积的原理。

从数学上理解这一点，考虑梯度。单个样本 *x* 的梯度，我们称之为 *g*，是损失函数 *L* 对模型所有参数 *θ* 的偏导数向量。它告诉我们，当我们对每个权重进行微小改变时，损失会如何变化：

![figure](images/017/003-dandekar-ch6-eqs-0x.png)

对于标准的 mini-batch *B* 个样本，用于权重更新的最终梯度是批量中每个样本梯度的平均值：

![figure](images/017/004-dandekar-ch6-eqs-1x.png)

现在，假设我们期望的批量大小 *B*（例如，64）对于我们的 GPU 来说太大，GPU 只能处理较小的“物理”批量大小 *b*（例如，16）。我们可以将大型有效批量分成 *N* 个较小的块，其中 *N* = *B*/*b*。在我们的例子中，64/16 = 4 块。


梯度累积指出，我们可以通过首先计算每个较小块的平均梯度（*g_chunk_1*、*g_chunk_2* 等等），将它们相加，然后再对最终和进行平均，从而得到相同的 *g_batch*。关键是 PyTorch 的 `loss.backward` 调用，它会在我们不将它们清零的情况下，自然地将新的梯度累积（相加）到每个参数的 `.grad` 属性中。

### 6.4.2 代码中的梯度累积

比较标准训练循环与梯度累积循环，可以看清这一原理如何落地。目标是用大小 16 的物理批次达到 64 的有效批次大小，这需要四个累积步骤。

标准训练循环试图一次性处理全部 64 个样本。如果这适合内存，更新将在每次迭代上发生。

##### 表 6.25 标准训练循环（简化）

```python
# Desired batch_size = 64, but this would crash on a small GPU
for batch in dataloader: # Dataloader provides batches of 64
    # 1. Forward pass
    outputs = model(batch)
    loss = loss_function(outputs, batch.labels)
    # 2. Backward pass (calculates gradients for the full batch)
    loss.backward()
    # 3. Update weights (takes a step)
    optimizer.step()
    # 4. Zero the gradients for the next batch
    optimizer.zero_grad()
```

现在看梯度累积版本。关键区别在于 `optimizer.step` 和 `optimizer.zero_grad` 的条件执行。

##### 表 6.26 梯度累积循环（简化）

```python
accumulation_steps = 4
# Dataloader now provides small batches of 16
for i, batch in enumerate(dataloader):
    # 1. Forward pass (on the small batch)
    outputs = model(batch)
    loss = loss_function(outputs, batch.labels)
    # Normalize the loss
    loss = loss / accumulation_steps  #1
    # 2. Backward pass (accumulates gradients for the small batch)
    loss.backward()  #2
    # 3. Update weights only after enough steps
    if (i + 1) % accumulation_steps == 0:  #3
        optimizer.step()  #4
        optimizer.zero_grad()  #5

#1 对每个小批次的损失进行归一化  
#2 累积梯度，将它们加到现有的梯度上  
#3 检查我们是否已经处理了足够的累积步骤  
#4 使用累积的梯度更新权重  
#5 仅在权重更新后清除梯度  
```
#### 追踪执行过程

梯度累积之所以有效，是因为每次反向传播后不会清除梯度。追踪前四次迭代：

-   *迭代 1* (`i = 0`)—`loss.backward`() 计算第一批 16 个样本的梯度。它将它们存储在每个参数的 `.grad` 属性中。`if` 条件为 `false`，因此我们跳过 `step` 和 `zero_grad`。梯度没有被清除。
-   *迭代 2* (`i = 1`)—`loss.backward`() 再次在第二批 16 个样本上被调用。PyTorch 自动将（累积）这些新梯度添加到已存储的梯度中。`.grad` 属性现在包含来自 32 个样本的梯度总和。`if` 条件仍然为 `false`。
-   *迭代 3* (`i = 2`)—过程重复。`.grad` 属性现在包含来自 48 个样本的梯度总和。`if` 条件仍然为 `false`。
-   *迭代 4* (`i = 3`)—`loss.backward` 被第四次调用。`.grad` 属性现在包含所有 64 个样本的梯度总和，`if` 条件 `(i + 1) % 4 == 0` 现在为 `true`。
    - 调用 `optimizer.step`。优化器根据累积的梯度（代表完整的有效批次 64）更新模型权重。
    - 最后调用 `optimizer.zero_grad`，清除 `.grad` 属性，以便开始累积下一个有效批次。

结果？我们成功地使用从 64 个样本计算出的梯度更新了我们的模型，尽管在任何给定时刻内存中只有 16 个样本。

#### 梯度累积的优缺点

梯度累积有一个明显的优势：它允许我们在内存受限的硬件上训练具有较大的有效批次大小，这在其他情况下是不可能的。因为较大的批次大小通常能带来更稳定的训练，并可能得到泛化能力更好的模型，这是显著的优势。从较大的有效批次计算出的梯度能提供更准确的关于数据集的“真实”梯度估计，减少权重更新的噪声，并带来更平滑的损失面下降路径。

然而，这伴随着一个主要且不可避免的缺点：它增加了训练时间。在我们的例子中，对于每个优化器步骤，我们执行四次前向传递和四次反向传递。一个能够原生处理全部 64 个样本的 GPU 只会为同一个更新执行一次前向和一次反向传递。我们明确地在时间和内存之间进行了权衡。

这引出下一个关键问题。如果我们有更多的硬件，如何利用它们不仅来适配更大的批次，而且使整个流程更快？这就是并行计算发挥作用的地方。

请注意，尽管你可以使用我们刚刚介绍的技术在单个消费级 GPU 上训练基准 MiniDeepSeek，但运行即将到来的并行计算脚本将需要多个 GPU。如果你想要执行这些多 GPU 代码示例，但自己没有硬件，你不需要在 AWS 上花费企业级的价格；相反，你可以从 RunPod 或 Vast.ai 等社区云服务那里租用临时多 GPU 实例，每小时只需几美元。即使你只是跟着阅读而不租用硬件，理解这些并行扩展技术对于理解 DeepSeek 是如何训练的也是至关重要的。

### 6.4.3 数据并行： “更多 GPU，更少时间” 的方法

训练大型模型很慢，梯度累积虽然解决了内存问题，但增加了训练时间。加速训练的最直接方法是使用更多硬件。这引出了我们第一个主要的并行计算策略：数据并行。

核心思想很直观：如果一个 GPU 可以处理一批 16 个样本，那么四个 GPU 可以同时处理四批 16 个样本。通过将大批次分散到多个设备上，我们可以并行运行所有数据块的前向和反向传递。目标是比单个 GPU 更快速地计算整个批次的梯度。

如图 6.3 所示，首先将大批量数据分割成多个小批量，并将每个小批量分配给不同的 GPU。每个 GPU 加载整个模型的相同副本。一旦小批量被分发，每个 GPU 都对其本地数据切片执行自己的前向和后向传递。在所有设备完成梯度计算后，这些梯度被收集、聚合并在 GPU 之间进行平均。这种集体同步确保所有模型副本应用相同的参数更新，使它们的权重在下次迭代中完美对齐。

![figure](images/017/005-CH06_F03_Dandekar.png)

##### 图 6.3 数据并行的流程。大批量数据被分片成小批量，每个 GPU 使用其本地模型副本处理一个小批量。

在 PyTorch 中，这种策略有两种主要实现：较旧的 `nn.DataParallel`（DP）和现代行业标准 `nn.DistributedDataParallel`（DDP）。尽管它们具有相同的高级目标，但它们的工作方式不同。下面分别考察两种实现的工作原理。

### 6.4.4 方法 1：nn.DataParallel

DP 是一种较旧且实现更简单的方法。它使用一个集中式模型，其中一个 GPU 被指定为主或“默认”设备（通常是 `cuda:0`）。使用 DP 进行单个训练步骤的过程如下：

1.  *分发*  —完整的数据批量被加载到主 GPU 上。主 GPU 然后将批量中的较小块分发到所有其他可用的 GPU。它还在每次前向传递时将整个模型复制到每个其他 GPU。
2.  *并行前向传递*  —每个 GPU 对其数据切片执行一次前向传递。
3.  *收集*  —每个 GPU 的输出（logits）被发送回主 GPU。
4.  *集中计算*  —主 GPU 收集所有输出，计算总损失，并协调反向传递。但反向传递并不局限于主 GPU：每个 GPU 并行计算其数据切片的参数梯度，而主 GPU 的特殊作用是在更新权重前收集和聚合这些梯度。
5.  *更新并重复*  —主 GPU 使用最终梯度来更新其模型权重的副本。对于下一批数据，它必须再次将这个新更新的模型复制到所有其他 GPU。

尽管实现简单，这种集中式设计存在显著缺点，使其不适合严肃的 LLM 训练。主 GPU 成为一个巨大的瓶颈，因为它比任何其他设备都承担了更多的工作，所有网络流量都通过这个单点进行。这导致严重的负载不平衡和可扩展性差。因此，DP 很少用于现代大规模训练。

### 6.4.5 方法 2：nn.DistributedDataParallel

DDP 是解决 DP 根本缺陷的现代行业标准方法。它不是集中式模型，而是将每个 GPU 视为一个独立的对等节点，为每个 GPU 启动一个单独进程。这种去中心化、“委员会”方法创建了一个负载均衡、高效且在实践中可扩展性远超 DP 的系统。

以下是 DDP 的步骤：

1.  *设置*  —在训练开始之前，模型的副本会被放置在每个 GPU 上的独立进程中。每个进程也会初始化自己的优化器，该优化器仅管理其 GPU 上的模型副本。
2.  *数据分片*  —数据集被分片，这意味着每个进程都会获得其自己的独特数据切片用于批次处理。没有中央 GPU 管理数据分发。
3.  *并行前向和后向传递*  —每个进程（在每个 GPU 上）将其数据通过其本地模型副本，计算其本地损失，并执行后向传递以计算其本地权重的梯度。每个 GPU 的工作负载均匀分布，因为每个进程都拥有相同的计算切片。
4.  *全归约步骤*  —这是 DDP 效率的核心。一旦一个进程完成计算某一层的梯度，它就会立即开始将其梯度传达给其同伴。GPU 进程使用高效的通信算法（如 Ring-AllReduce）来在所有进程中平均梯度。这种通信通常与后向传递计算重叠，隐藏了其大部分延迟。
5.  *并行更新*  —当后向传递完成时，每个进程都拥有整个全局批次的相同、平均的梯度。它们都可以在其权重副本上本地并行运行优化器步骤。
6.  *保持同步*  —因为所有模型副本都从相同的权重开始并应用了相同的更新，它们保持同步，准备好进行下一批次。没有中央瓶颈，也不需要“老板”GPU。

注意  关于 DDP 的一个快速类比：想象有几位会计师（即 GPU），每位都得到同一本账簿（即模型）的副本以及不同的收据堆（即他们的数据切片）。每位会计师处理自己的收据并记录他们打算进行的修正。然后，他们不是将所有内容寄给一位总会计师，而是通过电话会议平均他们的修正（即 all-reduce 步骤），以便每个人都能将相同的更新应用于他们的相同账簿。由于他们从相同的初始状态开始并应用了相同的更新，因此他们的账簿始终保持完美同步——没有“老板”会计师来瓶颈化工作。

### 6.4.6 DDP 的实用实现

DDP 需要一种略微不同的方式来启动我们的训练脚本以及在代码中进行一些关键设置。DDP 需要一个启动器来设置分布式环境。该启动器为每个 GPU 创建一个进程，并为每个进程分配一个唯一的 ID（称为 *rank*）。现代推荐的方式是使用 `torchrun`。在这里，我们使用 `torchrun` 来使用这台机器上所有的四个 GPU，并在四个进程中分别运行 train.py 脚本：

torchrun --nproc_per_node=4 train.py --args

为了有效使用 DDP，我们首先初始化进程组。这一步建立了所有参与进程之间的通信通道——这是分布式环境中的“会议电话”设置。

接下来，每个进程必须分配到特定的 GPU；像 `torchrun` 这样的工具提供了 `LOCAL_RANK` 环境变量，以确保每个进程都能正确地绑定到指定的设备。一旦设备映射完成，我们将标准的 PyTorch 模型包装在 `DistributedDataParallel` 类中。这个包装器至关重要，因为它拦截反向传播过程，并自动管理梯度同步所需的 all-reduce 操作。最后，为了确保每个 GPU 都能接收到数据集的唯一部分，我们依赖于 `DistributedSampler`，它将数据分区，以便每个进程在每个训练步骤中都处理一个不同的分片。

##### 表 6.27 PyTorch 中 DDP 的关键设置步骤

```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
# 1. Initialize the process group
dist.init_process_group(backend='nccl')  #1
# 2. Assign the device for the current process
local_rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local_rank)
# 3. Wrap the model
model = MiniDeepSeekM().to(local_rank)
ddp_model = DDP(model, device_ids=[local_rank])  #2
# 4. Use the distributed sampler for the dataloader
train_sampler = DistributedSampler(train_dataset)
train_dataloader = DataLoader(train_dataset, 
batch_size=..., sampler=train_sampler)  #3

#1 'nccl'是 NVIDIA GPU 的标准、高度优化的后端。  
#2 DDP 包装器处理所有梯度同步。  
#3 采样器确保每个进程获得唯一的数据分片。  
```

完成此设置后，训练循环的其余部分几乎与单 GPU 循环相同，但我们使用 `ddp_model` 而不是 `model`。DDP 包装器在后台处理所有复杂的通信。

### 6.4.7 DDP 和梯度累积

此时，我们可以同时解决两个主要瓶颈：内存和时间。DDP 通过将计算分散到多个 GPU 上来解决时间瓶颈。而梯度累积通过让我们模拟一个在单个设备上永远无法容纳的非常大的批次大小来解决内存瓶颈。这两项技术共同构成了几乎所有大规模 LLM 训练背后的基础扩展策略。

考虑一个实际场景。假设我们的目标有效批次大小是 4,096，这通常对于稳定的优化是必需的，但单个 A100 GPU 只能容纳一个物理批次大小的 8 个样本。在单个 GPU 上进行训练速度太慢，但我们有访问一台配备八个 A100 GPU 的机器。通过在所有八个设备上以 DDP 运行我们的训练脚本，我们立即将吞吐量扩展了大约八倍，因为每个 GPU 都独立地处理自己的批次。每个 GPU 处理一个包含八个样本的批次，因此在完整的正向和反向传递中处理的总数据量是

global_batch_size = per_gpu_batch_size * num_gpus
global_batch_size = 8 * 8 = 64

然而，我们的目标仍然是 4,096 的有效批次大小。为了达到这个目标，我们依赖于梯度累积。所需的累积步数是

accumulation_steps = target_batch_size / global_batch_size
accumulation_steps = 4096 / 64 = 64

这意味着每个 GPU 执行其正向和反向传递 64 次，在跨设备进行一次同步更新之前在本地累积梯度。结果，我们实现了 4,096 批次大小的稳定性优势，同时以 8 个 GPU 并行运行的吞吐量进行训练。这些技术共同解决了内存和时间瓶颈。

## 6.5 模型并行


将分布式数据并行（DDP）和梯度累积相结合以解决训练时间和批处理大小的内存瓶颈，依赖于一个关键假设：模型的完整副本可以放在单个 GPU 上。随着模型参数规模增长到数百亿个参数，这一假设不再成立。模型参数（权重）、梯度以及优化器状态（例如 Adam 的动量）的巨大规模很容易超出单个 GPU 的显存（VRAM）。像 DeepSeek-V3 这样拥有 6710 亿参数的模型，仅权重就需要大约 1.3TB 的 VRAM（以 2 字节半精度计算，671B × 2 字节 ≈1.34TB）；即使以 1 字节 FP8 计算，也需要大约 671GB——远超任何单个 GPU 所能提供的显存。

数据并行无法解决这个问题。实际上，由于 DDP 在每个 GPU 上复制整个模型，它并未为模型节省内存。当模型过大无法容纳时，我们必须转向一类统称为*模型并行*的新技术族。其核心思想很简单：不是分割数据，而是将模型本身分割到多个 GPU 上。

### 6.5.1 模型并行的关键术语

在探索不同的模型分割策略之前，先定义几个关键术语，这些术语对于理解这些技术的工作原理及其评估方法至关重要：

-   *通信*  *—* 并行计算中的主要开销来源是 GPU 之间交换数据（张量）。不同的策略具有不同的通信模式（例如，我们在 DDP 中看到的 all-reduce）。任何高级并行技术的目标都是最小化通信量，甚至更好，将其与计算重叠，使其变得“免费”。
-   *微批处理*  *—* 数据批次的一小部分。与其一次性处理 32 个批次的全部数据，你可以将其拆分为 8 个大小为 4 的微批次。这个概念对于实现流水线并行效率至关重要。
-   *阶段*  *—* 更大计算流水线的一部分。在模型并行中，一个阶段通常是一组放置在单个 GPU 上的模型层。数据（激活值）从阶段 0（GPU 0）流到阶段 1（GPU 1），依此类推。
-   *“气泡”（或流水线气泡）* *—* 这是理解流水线并行效率的最重要概念。它指的是 GPU 在等待前一个阶段的数据到达（在前向传播期间）或等待后一个阶段的梯度信号到达（在反向传播期间）时的空闲时间。较大的气泡意味着昂贵的 GPU 处于闲置状态，这极其低效。高级流水线技术的首要目标是最小化这种气泡。

### 6.5.2 流水线并行：装配线方法

最直观且广泛使用的模型并行形式是 *流水线并行* 。与在层内拆分计算（如张量并行）不同，流水线并行是在层之间拆分模型。它将 Transformer 块的序列划分为几个连续的块，称为 *阶段* ，并将每个阶段放置在不同的 GPU 上。数据随后从一台 GPU 流向下一台，就像产品在装配线上移动一样。

### 6.5.3 简易调度（GPipe）和流水线气泡

引入该技术的奠基性论文是 Google 的“GPipe：通过微批处理流水线并行实现轻松扩展”（2019 年；[https://arxiv.org/pdf/1811.06965](https://arxiv.org/pdf/1811.06965)）。其实现突出了流水线并行的核心挑战：气泡。为了使流水线工作，我们必须将大型训练批次拆分为较小的微批次。然后通过将这些微批次依次输入到第一阶段来填充流水线。

我们创建了一个该过程的动手可视化，通过在四台 GPU 上训练一个简单模型来生成本节中图表所示的时间线。你可以在本书的 GitHub 存储库中找到该实验的完整代码，该实验是在四台 NVIDIA RTX 4090 GPU 上运行的。我们鼓励你探索它，以了解这些调度是如何实现的。先从分析 GPipe 调度的第一个阶段开始。

#### 阶段 1：前向传递（填充流水线）

在这个阶段，所有微批都从第一阶段被推送到最后阶段。这个过程是顺序的：GPU 1 不能开始处理一个微批，直到 GPU 0 完成它并传递结果激活。如图 6.4 所示，这会形成一个显著的延迟。GPU 1 空闲一个时间步，GPU 2 空闲两个时间步，GPU 3 空闲三个时间步，都在等待第一个微批通过系统。在正向传递开始时的这个初始空闲期是管道气泡的前半部分。只有当管道“满”了，即每个 GPU 都在处理不同的微批时，系统才能达到最大利用率。

![figure](images/017/006-CH06_F04_Dandekar.png)

##### 图 6.4 一种简单管道调度中的正向传递。每个 GPU 必须等待前一个 GPU 完成一个微批的工作。条形图左侧的白色区域表示初始空闲时间（“气泡”），此时管道正在填充。

这段空闲时间直接是顺序数据依赖性的结果。追踪前几个微批次的时间步，就能看得很清楚。我们假设有八个微批（标记为 1–8）和四个 GPU：

-   *在时间步 1—*GPU 1 处理微批 1。GPU 2、3 和 4 空闲，等待数据。
-   *在时间步 2*—GPU 1 将微批 1 的输出发送到 GPU 2。当 GPU 2 处理微批 1 时，GPU 1 开始处理微批 2。GPU 3 和 4 仍然空闲。
-   *在第 3 个时间步—* 流水线继续填充。GPU 3 开始处理微批次 1，GPU 2 开始处理微批次 2，GPU 1 开始处理微批次 3。GPU 4 保持空闲。
-   *在第 4 个时间步—* 流水线最终填满。GPU 4 开始处理微批次 1，其他 GPU 处理后续的微批次。

如图 6.4 所示，*N* − 1 个时间步过后（其中 *N* 是 GPU 的数量），最后一个 GPU 才开始工作。这种启动延迟造成了效率低下。

#### 阶段 2：反向传递（清空管道）

一旦所有微批次完成正向传递，反向传递的过程就会逆转。梯度必须从最后一个阶段（GPU 4）开始计算，并反向通过流水线传播。这是因为任何给定层的梯度计算都依赖于下一层的梯度。

这会形成一个“清空”阶段，与初始的“填充”阶段相对应。如图 6.5 所示，早期阶段的 GPU（如 GPU 1 和 GPU 2）保持空闲，等待梯度信息从后期阶段回流。反向传递结束时的空闲时间构成了流水线气泡的后半部分。

![figure](images/017/007-CH06_F05_Dandekar.png)

##### 图 6.5 简单流水线调度中的反向传递。过程从最后一个 GPU 开始反向进行。条形图右侧的白色区域表示管道清空时的空闲时间。

这个耗尽过程也是顺序的。微批处理 8 的反向传递必须在 GPU 4 上完成，然后才能将其输入梯度发送到 GPU 3。只有到那时，GPU 3 才能计算微批处理 8 的反向传递，依此类推。这种依赖性意味着，例如 GPU 1 必须等待所有其他 GPU 在一个给定的微批处理上完成它们的反向传递，然后才能开始自己的工作。

#### 问题：可视化组合气泡

当我们把前向传递和反向传递合并到一个单一的调度中时，GPipe 的低效性变得明显。模型首先执行所有微批处理的整个前向传递，然后才开始整个反向传递。

如图 6.6 所示，GPU 在总时间的大部分时间内处于空闲状态。填充阶段和耗尽阶段的空闲时间加在一起，在计算调度中间形成一个大的气泡。这个气泡代表了未被使用的宝贵 GPU 资源。这个气泡的大小与流水线阶段（GPU）的数量成正比，使得对于需要许多阶段的深度模型，这种朴素调度极其低效。下一代流水线并行技术旨在解决这个缺陷。

![figure](images/017/008-CH06_F06_Dandekar.png)

##### 图 6.6 组合的 GPipe 调度，显示流水线气泡。前向传递和反向传递之间的空闲时间块（空白区域）代表大量浪费的计算资源。

### 6.5.4 1F1B 调度：消除气泡

GPipe 调度方案的低效性催生了一种更智能的交错调度方法，最常见的是称为 *1F1B*（一次正向，一次反向）。这项关键优化使得现代流水线并行成为可能，并且被所有主要的训练框架所采用。

1F1B 背后的核心思想很简单：为何等待？与其先运行所有正向传递再运行所有反向传递，为何不在微批次的正向传递完成后立即开始其反向传递？这允许 GPU 交错进行正向和反向计算，使它们保持忙碌而不是空闲。

这个过程将流水线执行分为三个阶段：一个短暂的预热阶段以填满流水线，一个高度高效的稳定阶段，在此期间 GPU 持续工作，以及一个短暂的冷却阶段以排出最终梯度。图 6.7 中的可视化比 GPipe 的密度要高得多。空闲的大块时间消失了，取而代之的是紧密排列的交替正向和反向任务序列。追踪其工作原理，就能理解其优势。

![figure](images/017/009-CH06_F07_Dandekar.png)

##### 图 6.7 1F1B 交错调度。在稳定阶段期间，正向和反向传递交替进行。在此渲染时间轴中可见的小间隙是分析分辨率的伪影，而不是调度本身的问题。在真正的 1F1B 中，每个 GPU 在冷却阶段连续执行其剩余的反向传递。

1F1B 调度不是单一阶段，而是一个由三个阶段组成的序列。分析流水线中间的 GPU（如 GPU 2）的时间轴，就能看出它的工作方式：

1.  *第一阶段* : *预热*  —管道仍需初始填充。GPU 2 必须等待 GPU 1 处理第一个微批次。它执行几次前向传递（例如，针对微批次 1 和 2）以将数据推入管道。这种初始的、不可避免的延迟是预热气泡，表现为每个 GPU 时间线开始处的小空闲区域。
2. *第二阶段：稳定状态*——这是核心优化发生的阶段。一旦 GPU 2 完成微批次 *i* 的前向传递，它立即寻找其他工作。而不是等待开始微批次 *i* \+ 1 的前向传递（这可能尚未到达），它检查较早的微批次（例如，*i* – 1）的梯度是否已从下一阶段（GPU 3）到达。如果已到达，GPU 立即开始该微批次的后向传递。现在它不断交替：前向 -> 后向 -> 前向 -> 后向。这种交错使 GPU 在大多数训练步骤中保持忙碌。
3.  *第三阶段* *: 冷却*  —当所有前向传递完成时，GPU 2 必须完成仍在管道中传播的剩余后向传递。这会在图 6.7 所示的最末端创建一个小冷却气泡。

通过消除大的中央气泡，1F1B 调度使 GPU 在总步骤时间的更大部分保持忙碌。这转化为实际训练速度和吞吐量的巨大改进。微批次越多，稳定状态时间越长，预热和冷却气泡对整体效率的影响越小。

然而，在此需要理解一个理论上的细微之处。管道的最大可达到的 GPU 利用率或效率由计算时间与总时间（计算时间+气泡时间）的比率决定。管道效率的公式通常表示如下：

![figure](images/017/010-dandekar-ch6-eqs-2x.png)


理论上，对于给定的微批次数量和阶段数，GPipe 和 1F1B 的最大可达到利用率是相同的。两种调度都存在相同的开销，即填充和排空管道所需的（阶段数– 1）个气泡步骤。如果我们有 8 个微批次和 4 个阶段（GPU），气泡大小为 4 − 1 = 3，并且两种调度的理论效率都是 8/(8 + 3) ≈ 73%。

既然理论效率相同，为什么 1F1B 被认为更优越并被用作行业标准？答案在于一个公式未能捕捉到的实际优势：内存效率。

这两种调度之间的关键区别在于 GPU 必须保留其在前向传递期间计算的中介激活的时间长度。这些激活在反向传递中是必需的，因此它们不能立即丢弃。

在 GPipe 调度中，GPU 必须在长时间、不间断的前向阶段期间计算并存储所有微批次的激活。峰值内存与微批次的总数成正比。

在 1F1B 调度中，GPU 处理微批次 *m_i* 的前向传递，存储其激活，然后相对较快地处理 *m_i* 的反向传递，并可以立即丢弃存储的激活。

这种“先进先出”的行为意味着在 1F1B 调度中，任何给定时刻所需的峰值内存显著降低。通过减少峰值激活内存占用，1F1B 允许我们在相同的 VRAM 预算内使用更多的微批处理。

正如效率公式所示，增加微批处理的数量是降低气泡相对影响、使流水线效率更接近 100%的最有效方法。因此，尽管 GPipe 和 1F1B 在固定数量的微批处理下具有相同的理论效率，但 1F1B 更优越的内存管理在实际中允许我们使用远更多的微批处理，从而带来更高的实际 GPU 利用率。这就是它成为所有现代大规模训练框架事实标准的原因。

1F1B 调度解决了标准 Transformer 的气泡问题。然而，正如第四章所示，引入 MoE 层会再次带来巨大的通信瓶颈。在不同 GPU 上的专家之间洗牌 token 所需的全对全通信可能比流水线气泡更耗时。仅仅运行 1F1B 调度是不够的；这个新的、繁重的通信步骤将再次使 GPU 空闲，等待不同阶段之间的数据交换。

这是 DeepSeek 团队通过其训练基础设施解决的挑战。他们提出了一个问题：我们能否设计一个流水线调度方案，不仅像 1F1B 那样交错前向和后向传递，还能隐藏昂贵的 MoE 通信？答案是肯定的，解决方案是一个高度优化的双向调度方案，团队将其命名为 *DualPipe 并行* 。

### 6.5.5 DeepSeek 的创新：DualPipe 并行

MoE 层将不同的 token 路由到不同的专家，而这些专家很少位于同一 GPU 上。因此，每个 MoE 层增加了一个跨 GPU 的大数据交换步骤，其中 token 必须动态重组并发送到其选定专家所在的设备。

这个 token 重排步骤成本很高。对于像 DeepSeek-V3 这样非常大的 MoE 模型，这种通信成本可能超过 1F1B 最初解决的流水线气泡：即使流水线完美平衡，GPU 在等待 MoE 通信完成时仍然会经历大量空闲时间。

DualPipe 的核心创新是一个我们称之为*流水线折叠*的概念。在标准流水线中，模型的层是按顺序分布的，就像被切开的面包。如果你有八个 GPU，GPU 0 获得第一层，GPU 1 获得第二层，以此类推。

DualPipe 重新安排了这项任务。单个 GPU 负责两个非连续的阶段：一个从模型的开始，另一个从模型的结束。这重新分配了阶段，以便每个 GPU 处理一个早期阶段和一个晚期阶段。对于一个包含八个阶段的流水线，在四个物理 GPU（或 *rank*）上运行时，映射关系如下：

-   *Rank 0 (GPU 0)*—包含阶段 0（层 1–10）和阶段 7（层 71–80）
-   *Rank 1 (GPU 1)*—包含阶段 1（层 11–20）和阶段 6（层 61–70）
-   *Rank 2 (GPU 2)*—包含阶段 2（层 21–30）和阶段 5（层 51–60）
-   *Rank 3 (GPU 3)*—包含阶段 3（层 31–40）和阶段 4（层 41–50）

这种折叠布局支持更高级的调度。

### 6.5.6 DualPipe 调度：隐藏 MoE 通信

DualPipe 的关键创新不仅在于其双向调度，还在于其细粒度的计算-通信重叠。1F1B 交错整个前向和后向传递，而 DualPipe 将这些传递分解为更小的组成部分——注意力、MLP（专家）和昂贵的全对全通信——并仔细重新排列。

如图 6.8 所示，该调度计划极其复杂。调度器确保在通信密集型操作（如 MoE 的全对全操作）运行一个微批次的同时，计算密集型操作（如专家或注意力）在另一个微批次中运行。在这个示例调度中，“权重反向传播”计算可能紧挨着“正向传播”计算调度，让 GPU 的计算核心和网络硬件并行工作。双色“重叠正向 & 反向传播”块展示了这一点：一个微批次的正向传播与另一个微批次的反向传播同时进行。这种细粒度重叠让 DualPipe 有效隐藏了巨大的全对全通信成本，解决了在大规模训练 MoE 模型时的主要瓶颈。

![figure](images/017/011-CH06_F08_Dandekar.png)

##### 图 6.8 DualPipe 的细粒度重叠调度。正向、反向和重叠任务被调度以保持 GPU 持续繁忙并隐藏通信延迟。

DeepSeek 论文描述了一个真正的双向 DualPipe 调度计划，该计划同时运行两个数据流，但我们将关注一个更常见且直观的变体，该团队也开源了：DualPipeV，也称为“二分”或“V 形”调度。这个实用变体提供了类似的优点，但数据流更简单。

### 6.5.7 更实用的实现：DualPipeV 调度

全双向 DualPipe 调度方案功能强大，但管理起来可能比较复杂，因为它需要将两个独立的数据流输入到管道中。DeepSeek 的 DualPipeV 变体在管道气泡方面实现了类似的减少，同时使用单个连续的微批次流。这种简化并非没有代价：通过驱动单个微批次流而不是两个相反方向的流，DualPipeV 恢复了全双向调度的大部分——但不是全部——的气泡减少效果，以牺牲一点峰值效率为代价，换取了更简单的实现。

在 DualPipeV 调度方案中，一个微批次会“向下”穿过折叠管道的一侧，然后“向上”穿过另一侧，形成一个独特的“V”形状。以在四个 GPU 上运行的八阶段模型为例追踪这个过程：

-   *下行*  —微批次从设备 0（阶段 0）开始，被传递到设备 1（阶段 1），然后到设备 2（阶段 2），最后到达设备 3（阶段 3）。
-   *转向*  —在“V”的底部，设备 3 将阶段 3 的输出输入到阶段 4 的输入（它也持有该阶段的数据）。管道在一个设备上转弯。
-   *上行*  —数据反向流动，从设备 3（阶段 4）到设备 2（阶段 5），然后到设备 1（阶段 6），最后在设备 0（阶段 7）完成其前向传递。

反向传递遵循相同的反向“V”路径。如图 6.9 所示，通过交错不同微批次的前向和反向传递，该调度方案显著减少了管道气泡，就像 1F1B 一样，但使用的物理设备数量减半。

![figure](images/017/012-CH06_F09_Dandekar.png)

##### 图 6.9 DualPipeV 的 V 形调度。微批处理通过前半部分阶段向下流动，然后通过后半部分阶段向上流动，在仅使用 *N*/2 个 GPU 的情况下最小化气泡，适用于 *N* 级流水线。

然而，这带来了我们之前识别的关键权衡。由于此折叠流水线中的每个 GPU 持有两个阶段的层数，它必须存储比标准 1F1B 流水线多一倍的参数。这是有意的工程选择：我们用更多 VRAM 换取参数，以减少流水线气泡，并在 MoE 模型的情况下隐藏通信开销。对于 DeepSeek-V3 这样其他技术（如 FP8 和专家并行）已经减少每 GPU 参数内存的系统，这种权衡非常有利。

### 6.5.8 权衡

每种并行技术都针对特定的瓶颈，并带有其自身的权衡：

-   *梯度累积*  — 通过用计算时间换取内存来解决批处理大小内存限制。
-   *分布式数据并行（DDP）* — 通过使用更多硬件解决训练时间瓶颈，但要求整个模型适合每个 GPU。
-   *流水线并行（GPipe）* — 通过将层分布在 GPU 上解决模型大小瓶颈，但其原始调度存在大量 GPU 空闲时间（气泡）。
-   *1F1B 调度*  —通过交错前向和后向传递来减少（但不会完全消除）流水线气泡及其激活内存成本。由于 MoE 模型需要所有到所有的通信，其效率进一步受到阻碍。
-   *DualPipe/DualPipeV*  —通过使用折叠的 V 形调度来解决 MoE 通信瓶颈，该调度支持细粒度重叠。但这需要每个 GPU 使用两倍的参数内存。

这一进展展示了一个明确的工程模式：解决一个瓶颈往往会暴露另一个。DeepSeek 架构结合了专家并行和 DualPipe 风格的调度，代表了这些权衡的平衡，专门设计用于高效训练大规模 MoE 模型。

在你建立了对训练流水线的理解后，我们可以将注意力转向最后阶段：后训练。预训练赋予模型基础知识，但后训练阶段会对其进行优化，使其与人类偏好保持一致，并教会它专业技能。在下一章中，我们将探讨 DeepSeek 使用的后训练关键技术，包括监督微调和强化学习。

## 摘要

-   构建完整的训练流水线涉及准备数据集、定义模型架构、编写用于优化模型的训练脚本以及编写用于生成文本的采样脚本。
-   梯度累积通过依次处理较小的 mini-batch 并累积它们的梯度，然后执行一次权重更新，在内存受限的硬件上模拟出较大的有效批处理大小。
-   数据并行通过在多个 GPU 上复制整个模型，允许每个设备并行处理数据批次的不同分片，从而加速训练。
-   数据并行和梯度累积的结合是扩展训练的基础策略，解决了单 GPU 上模型的时空瓶颈问题。
-   流水线并行是一种模型技术，通过将模型的层拆分为阶段并在多个 GPU 上分布它们，解决“模型太大”的问题。
-   原始的 GPipe 调度由于流水线气泡（GPU 因等待流水线填满和排空而产生的空闲时间）而效率低下。
-   1F1B 交错调度通过交替前向和后向传递来减少流水线气泡，但在 MoE 模型中，其效率受到全对全通信瓶颈的阻碍。
-   双流水线并行（DeepSeek 的创新），采用“折叠”的流水线布局和细粒度调度，将计算与 MoE 通信重叠，以增加每个 GPU 的参数内存为代价，实现 MoE 模型的高效训练。
