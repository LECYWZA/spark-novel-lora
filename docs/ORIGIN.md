# Origin / 项目由来

## English

This project started from a concrete frustration: **DeepSeek-V4.1-Flash-1214's Chinese
webnovel prose often felt strongly AI-flavored and template-driven** — the kind of text
that reads like a report or a checklist rather than a human story. I liked **Gemini's**
prose style and wanted to move the local model toward it.

The path was: I saw **[christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f)**,
which runs the model on four DGX Sparks and supports an external **LoRA** slot. That
led me to the TinyERC adapter and to the LoRA author's training repository,
**[JordiPosthumus/ExamReflex](https://github.com/JordiPosthumus/ExamReflex)**
(TinyERC1/TinyERC2). I wondered whether I could train a LoRA of my own on the same four
Sparks. With AI assistance I built this repository and the four-node training pipeline,
and trained on 4×DGX Spark.

**Honest status:** this is early-stage work, and there has been no substantial
breakthrough yet. I only have four DGX Sparks — no larger cluster — so the four-node
prefix/suffix design is a constraint-driven workaround, not a claim of efficient
large-scale training. After training, mounting the adapter through owen's
`spark-ds41f` stack did change the generated text, but the result is **not yet at the
quality I want**. The first `short512` run moved several style metrics toward the human
references (see [`LESSONS_LEARNED.md`](LESSONS_LEARNED.md)), but it also has clear
failure cases; the balanced 1500-batch follow-up is the next iteration. If you need to
train your own DeepSeek 1214 LoRA on DGX Sparks, I hope this repository can help.

All model training ran on the four DGX Sparks. An online AI-agent API was used as the
operator — to drive SSH commands, run experiments and help write the code — not as
training compute; no cloud GPUs were used for training.

## 中文

这个项目源于一个很具体的困扰：**DeepSeek-V4.1-Flash-1214 写中文网文时 AI 味很重，
生成常常是模板式的**——读起来像说明书或对账本，而不是人在讲故事。我比较喜欢
**Gemini** 的文风，就想把本地模型的文风往那个方向拉。

路径是这样的：我看到了 **[christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f)**，
它能在四台 DGX Spark 上跑这个模型，并且支持外挂 **LoRA**；顺着 LoRA 又找到了训练
这个 LoRA 的作者的仓库 **[JordiPosthumus/ExamReflex](https://github.com/JordiPosthumus/ExamReflex)**
（TinyERC1/TinyERC2）。我就想：我能不能也用自己这四台 Spark 训一个 LoRA？于是借助
AI 帮我搭了这个仓库和四节点训练流水线，在 4×DGX Spark 上训练。

**实话实说：目前还是早期尝试，还没有取得实质性的突破。** 我只有四台 DGX Spark，
没有更多机器，所以四节点 prefix/suffix 是受资源限制逼出来的做法，并不是什么高效
大规模训练的宣称。训练完之后用 owen 的 `spark-ds41f` 仓库挂载我训的 LoRA 生成，
**输出确实有变化，但还没有达到我满意的效果**。第一轮 `short512` 在若干文风指标上
确实朝真人参考靠近了（见 [`LESSONS_LEARNED.md`](LESSONS_LEARNED.md)），但也出现了
明显的失败样例；接下来准备做配比更均衡的 1500 批训练。如果有人需要用 DGX Spark
训练自己的 DeepSeek 1214 LoRA，希望这个仓库能帮到你。

所有模型训练都在四台 DGX Spark 上完成；**在线 AI Agent 的 API 只是用来当“操作员”**
——通过 SSH 驱动命令、跑实验、协助写代码——不是拿来当训练算力的，训练没有用云端 GPU。
