# 第 2 章：搭建最小可运行内核：模型、消息与执行入口

很多团队做 Agent 框架，开局就想把 Planner、Memory、Tool Calling、Tracing、多 Agent 协作全部摆上来。名词不少，结构图也很热闹，真到落代码时，却连最基本的执行闭环都没跑通。

症结通常不在功能清单长短，而在底层 Runtime 还没有站稳。一个 Agent 框架，起步阶段至少要把四件事讲清楚：

- 模型怎么接
- 消息怎么存
- 执行入口怎么跑
- 系统在什么条件下停下

这几件事交代不清，后面的工具、记忆、规划就容易停留在概念层，执行层却经不起推敲。

这一章只做一件事：搭出一个最小、干净、可运行的 Agent 内核。它不追求一步到位，但骨架要先立住。这样后面的工具调用、状态扩展、执行循环，才有可靠的落脚点。

![第 2 章最小边界图](./images/ai-agent-framework-series-chapter-2-fig1.jpg)

---

## 2.1 先定义框架的最小目标和边界

第一版最常见的问题，不是做得太少，而是边界收不住。

所以动手之前，先把范围压实。当前这个最小版本，只解决下面几件事：

- 单 Agent
- 文本输入输出
- 命令行运行
- 面向一次任务执行
- 暂不接工具
- 暂不做长期记忆
- 暂不做 UI
- 暂不做多 Agent

这是工程上的克制。第一版的任务，是先确认最小执行链路能不能顺畅跑通：

`用户输入 -> 消息组织 -> 模型调用 -> 结果返回`

这一层还没跑顺，就急着叠加工具调用、状态编排、可观测性、插件系统，最后大概率会得到一个名词齐全、代码松散的半成品。

不少 Agent 项目也是这样起步失衡的：基础 Runtime 没有收好，功能一多，结构就开始发散；结构一散，后面每加一项能力，复杂度都会明显上升。

所以第 2 章的目标很明确：先做出一个最小可运行内核。它至少要满足三点：

- 链路完整，能真正执行
- 模块边界清楚，不把职责揉成一团
- 后续扩展有位置，不至于一加功能就返工

这一章先不追求功能多强，而是把内核做干净，让后面的能力接得上、长得开。

---

## 2.2 抽象模型层：别把框架和具体厂商绑死

在最小内核里，最该优先抽象的是模型层。

很多项目一开始就把某家模型 SDK 直接写进业务逻辑：收到用户输入，当场拼 prompt，直接发请求，再把结果打印出来。短期看确实省事，长期几乎一定返工。因为这种写法更像一层 SDK 胶水，离“框架”还有不小距离。

模型厂商会变，接口会变，计费方式会变，参数名也会变。真正需要稳定的，是你自己定义的调用协议。上层只关心一件事：给你标准化消息，你返回标准化结果。底下接的是 OpenAI、Anthropic、本地模型，还是内部网关，应该交给适配层处理。

一个最小可用的模型抽象，至少要统一这些信息：

- 输入消息 `messages`
- 模型标识 `model`
- 请求参数 `options`
- 返回文本 `content`
- 停止原因 `finish_reason`
- 用量信息 `usage`
- 异常处理 `error`

这层抽象看起来朴素，工程价值却很实在。后面很多能力，都建立在它上面：

- 切换模型供应商
- 增加超时、重试、限流
- 记录日志与 tracing
- 做 A/B 测试或模型路由
- 给上层 Runtime 提供稳定接口

先看一个最小接口：

```python
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class ModelResponse:
    # 把模型输出统一封装成框架内部可消费的结果对象。
    content: str
    finish_reason: str = "stop"
    # 这里先保留 usage，后面做计费、限流、观测都会用到。
    usage: Dict[str, int] = field(default_factory=dict)


class LLMClient:
    def generate(
        self,
        messages: List[dict],
        model: str,
        options: Dict[str, Any],
    ) -> ModelResponse:
        # 上层只依赖这一个统一入口，底层接谁由适配层自己解决。
        raise NotImplementedError
```

这里的重点，不在于类设计是否“面向对象”，而是先把调用姿势统一下来。后面无论换成什么模型，上层尽量只写这一句：

```python
response = llm.generate(messages, model="mock-model", options={})
```

抽象的价值就在这里：把变化关进边界，把稳定留给框架本身。否则今天接的是模型 SDK，明天改的是业务逻辑，后天就得全局返工。

![消息与模型调用关系图](./images/ai-agent-framework-series-chapter-2-fig2.jpg)

---

## 2.3 设计消息结构：系统消息、用户消息、助手消息

模型层解决的是“怎么调”，消息结构解决的是“拿什么调”。

在最小版本里，三类消息就够用：

- `system`：系统设定、角色、边界
- `user`：用户输入
- `assistant`：模型输出

很多初学者喜欢把 prompt 直接拼成一大段字符串。做个短 Demo 没问题，一旦进入多轮上下文、工具调用或状态管理，问题很快就会冒出来：历史不好裁剪，角色不好区分，后续扩展也没有明确落点。

所以消息最好一开始就是结构化对象，而不是字符串大杂烩。

一个最小消息对象，建议至少包含这些字段：

- `role`
- `content`
- `id`
- `timestamp`
- `meta`

其中 `meta` 很关键。它像一个预留插槽：这一章可能只放少量元信息，后面做工具调用、步骤编号、风险标记、来源追踪时，就能顺着接上。

换个角度看，消息并不只是聊天 UI 里的气泡，它是 Agent Runtime 的基础状态单元。

最小消息结构可以这样写：

```python
from dataclasses import dataclass, field
from typing import Any, Dict, Literal
import time
import uuid

Role = Literal["system", "user", "assistant"]


@dataclass
class Message:
    # role 决定这条消息在上下文里的职责，而不只是展示样式。
    role: Role
    content: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
    # meta 是给后续工具调用、追踪信息预留的扩展槽。
    meta: Dict[str, Any] = field(default_factory=dict)
```

有了这层结构，很多事情都会顺手得多：

- 你知道当前上下文里有哪些消息
- 你能分清系统规则、用户输入和模型输出
- 你可以明确记录消息生成时间和附加信息
- 后面加工具调用时，也能自然扩展出新的消息类型或元数据

消息历史为什么重要？因为对 Agent 来说，它不是“聊天记录”，而是最基本的运行状态。

没有结构化消息，所谓上下文管理就只能靠字符串拼接硬顶；而字符串拼接这种东西，写起来快，崩起来也快。你很难在一段很长的 prompt 里判断：哪些内容是系统约束，哪些内容是用户意图，哪些内容是上一步结果，更别说后面还要插入工具调用记录。

所以第 2 章要先把这件事定下来：上下文不是文本堆积，而是结构化状态。

---

## 2.4 写出第一个 `run()` 执行入口

有了模型抽象和消息结构，下一步就别再围着概念打转了，直接把执行链串起来。

这一节的目标很朴素：写出第一个真正可运行的入口。它至少要做到：

1. 接收用户输入  
2. 构造初始消息  
3. 调用统一模型接口  
4. 把模型输出写回状态  
5. 返回最终结果

但如果只写一个把 API 调起来的 `run()`，设计上还差半步。因为一个 Agent Runtime 不只是“调用一次模型”，还要具备循环雏形。哪怕当前版本只跑一轮，也应该先把“单步执行”和“循环执行”的关系摆清楚。

这里可以把执行逻辑拆成三层：

- `step()`：单步执行单元
- `run()`：一次性执行入口，当前版本通常调用一次 `step()`
- `run_loop()`：循环壳，用来驱动多轮执行

三者的关系可以这样理解：

- `step()` 负责“这一轮做什么”
- `run()` 负责“发起一次最小任务”
- `run_loop()` 负责“不断调用 `step()`，直到任务结束”

`step()` 是原子动作，`run()` 是单次入口，`run_loop()` 是循环调度器。后面第 4 章会把这个循环真正扩展成“思考 - 行动 - 观察”的闭环，这一章先把底盘搭起来。

下面是一段完整、简洁、可运行的最小代码示例。为了让逻辑更聚焦，这里用 `MockLLMClient` 模拟模型返回，不依赖具体厂商 SDK。

```python
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional
import time
import uuid

Role = Literal["system", "user", "assistant"]


@dataclass
class Message:
    # Message 是最小上下文单元，后面所有状态推进都围着它展开。
    role: Role
    content: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
    # meta 先保持轻量，但给步骤号、工具结果、追踪信息留好了挂载位。
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelResponse:
    # 这里故意不暴露厂商原始响应，避免上层 Runtime 被 SDK 细节反向绑架。
    content: str
    finish_reason: str = "stop"
    usage: Dict[str, int] = field(default_factory=dict)


class LLMClient:
    def generate(
        self,
        messages: List[Message],
        model: str,
        options: Dict[str, Any],
    ) -> ModelResponse:
        # generate() 是模型适配层的统一协议，上层只认输入消息和标准输出。
        raise NotImplementedError


class MockLLMClient(LLMClient):
    def generate(
        self,
        messages: List[Message],
        model: str,
        options: Dict[str, Any],
    ) -> ModelResponse:
        last_user = next((m for m in reversed(messages) if m.role == "user"), None)
        if not last_user:
            return ModelResponse(content="我没有收到用户输入。")

        text = last_user.content.strip()
        if not text:
            return ModelResponse(content="")

        return ModelResponse(
            content=f"你刚刚说的是：{text}",
            finish_reason="stop",
            usage={"prompt_tokens": 16, "completion_tokens": 9},
        )


@dataclass
class AgentState:
    # AgentState 把运行时状态集中管理，避免后续把控制变量散落到各个函数参数里。
    messages: List[Message] = field(default_factory=list)
    step_count: int = 0
    max_steps: int = 3
    done: bool = False
    last_error: Optional[str] = None


class Agent:
    def __init__(self, llm: LLMClient, model: str, system_prompt: str):
        self.llm = llm
        self.model = model
        self.system_prompt = system_prompt

    def build_initial_messages(self, user_input: str) -> List[Message]:
        return [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=user_input),
        ]

    def step(self, state: AgentState) -> Optional[str]:
        # step() 只负责推进一轮状态：读上下文、调模型、写回结果、判断是否结束。
        if state.done:
            return None

        if state.step_count >= state.max_steps:
            state.done = True
            return "任务停止：已达到最大步数限制。"

        state.step_count += 1

        try:
            response = self.llm.generate(
                messages=state.messages,
                model=self.model,
                options={},
            )

            if not response.content.strip():
                state.done = True
                return "任务停止：模型返回空结果。"

            assistant_message = Message(
                role="assistant",
                content=response.content,
                meta={
                    # 把 step、finish_reason、usage 挂进消息，后面追踪执行链时会很省事。
                    "step": state.step_count,
                    "finish_reason": response.finish_reason,
                    "usage": response.usage,
                },
            )
            state.messages.append(assistant_message)

            state.done = True
            return assistant_message.content

        except Exception as e:
            state.last_error = str(e)
            state.done = True
            return f"任务异常退出：{e}"

    def run(self, user_input: str) -> str:
        # run() 是给调用方用的最小入口，负责初始化状态并触发一次任务执行。
        state = AgentState(messages=self.build_initial_messages(user_input))
        result = self.step(state)
        return result or "没有生成结果。"

    def run_loop(self, user_input: str) -> str:
        # run_loop() 不处理单步细节，只负责持续调度 step()，直到状态显式结束。
        state = AgentState(messages=self.build_initial_messages(user_input))
        last_output = ""

        while not state.done:
            result = self.step(state)
            if result:
                last_output = result

        return last_output or "没有生成结果。"


if __name__ == "__main__":
    agent = Agent(
        llm=MockLLMClient(),
        model="mock-model",
        system_prompt="你是一个简洁、可靠的 AI 助手。",
    )
    print(agent.run("帮我解释一下什么是最小 Agent 内核"))
```

这段代码不长，但核心骨架已经齐了：

- `Message` 定义上下文载体
- `LLMClient` 屏蔽底层模型差异
- `AgentState` 保存运行时状态
- `step()` 负责单轮执行
- `run()` 提供最小调用入口
- `run_loop()` 提供循环骨架

![run() 与最小循环骨架](./images/ai-agent-framework-series-chapter-2-fig3.jpg)

### `step()`、`run()`、`run_loop()` 到底是什么关系

这组关系得先讲明白，不然后面一扩展，执行逻辑很容易搅在一起。

`step()` 是最小执行单元。它处理一轮状态推进：读取当前消息、调用模型、拿到结果、更新状态、决定是否结束。后面如果要加工具调用，本质上也是在扩充 `step()` 的职责：这一轮不一定直接产出最终答案，也可能先产出一个待执行动作。

`run()` 是面向使用者的最小入口。它通常封装一次任务执行：初始化状态，调用一次或少量几次 `step()`，最后返回结果。对外部调用者来说，`run()` 提供的是一个相对稳定的接口。

`run_loop()` 是调度层。它不关心单步内部细节，只负责反复调用 `step()`，直到状态满足退出条件。真正的 Agent Loop，通常也是从这里长出来的。

可以这样看：

- `step()` 解决“这一轮怎么推进”
- `run()` 解决“这个任务怎么启动”
- `run_loop()` 解决“这个系统怎么持续运行直到结束”

这个拆分看起来多了一层，实际上是在提前做边界管理。否则后面一旦进入多步任务，所有逻辑都会被塞进一个越来越臃肿的 `run()` 里。到那时，你调试的就不是 Agent 了，而是一团难以收拾的执行流程。

### 最小 Agent 循环怎么实现

最小循环本身并不神秘，本质上就是一段状态驱动的 `while`：

```python
while not state.done:
    result = self.step(state)
```

重点不在循环语法，而在“循环为什么能停下来”。

当前这版 `step()` 在成功拿到模型文本后就会把 `state.done = True`，所以 `run_loop()` 实际上通常只跑一轮。这个设计是有意为之，因为第 2 章只需要把循环骨架立住，不必提前把第 4 章的多步执行讲完。

但底盘先焊好很重要。到了后面真正做 Agent Loop 时，你只需要扩展 `step()` 的内部逻辑：

- 模型先判断下一步要做什么
- 如果要调用工具，就执行工具
- 把观察结果回填到消息历史
- 再进入下一轮 `step()`

第 2 章的 `run_loop()` 现在还只是个壳，但这个壳必须先在。一个框架后面能不能继续长，很大程度上就看它有没有把“单步执行”和“循环调度”拆开。

### 退出条件必须写明白

Agent 系统里很危险的一类 bug，不是回答错，而是停不下来。

所以哪怕是最小版本，也得把退出条件写成显式规则，而不是散落在若干个随缘 `return` 里。至少要覆盖这四类场景。

#### 1. 正常完成

模型成功返回有效文本，当前任务结束。

这是最理想的退出路径，也是大多数简单任务的常态。现在这个最小示例就是这样：一轮调用完成，直接停止。

#### 2. 达到 `max_steps`

```python
if state.step_count >= state.max_steps:
    state.done = True
    return "任务停止：已达到最大步数限制。"
```

这是最基本的保险丝。今天这版循环只跑一步，看上去用不上；但明天一旦进入多轮推理、工具调用或重试逻辑，没有 `max_steps`，死循环迟早会变成工程事故。

#### 3. 空结果退出

```python
if not response.content.strip():
    state.done = True
    return "任务停止：模型返回空结果。"
```

空结果不是小问题，而是“无法继续推进”的明确信号。这个时候继续硬跑下一轮，通常只会放大错误。所以空结果应该被当作正式退出条件，而不是悄悄吞掉。

#### 4. 异常退出

```python
except Exception as e:
    state.last_error = str(e)
    state.done = True
    return f"任务异常退出：{e}"
```

异常退出的重点不只是停下来，还要把原因留住。工程里最怕的不是失败，而是失败得没有痕迹。至少要把错误写进状态，让调用方知道这是异常结束，不是模型“突然没声了”。

到这里，最小执行系统才算完整。因为一个能跑的入口并不难，难的是它既能跑起来，也能停下来，还能告诉你为什么停。

---

## 2.5 为后续扩展预留哪些接口

最小内核跑通之后，下一步不是立刻堆功能，而是先确认：这个结构以后长不长得出来。

很多项目第一版能演示，一扩展就返工，原因往往不在代码写得少，而在扩展点没有留好。第 2 章虽然只做最小版，但至少要给后面三类能力留出接口位置。

### 1. 工具注册点

这一章还不接工具，但设计上最好默认：工具迟早会进来。

只要 Agent 继续往前走，工具早晚要接入。到那时，消息结构和执行流程都会变化：模型不再只返回文本，还可能返回一个待执行动作；工具执行完之后，结果还要重新喂回上下文。

所以现在就该预留：

- 工具注册表
- 工具调用入口
- 工具结果回填机制

这不算过度设计，而是在避免后面重写 `run()` 和 `step()`。

### 2. 状态管理点

当前 `AgentState` 字段不多，但这恰好说明一个关键事实：Agent 不是纯函数，而是一个带状态推进的系统。

今天你只存：

- `messages`
- `step_count`
- `max_steps`
- `done`
- `last_error`

后面你大概率还会加：

- 当前任务目标
- 中间观察结果
- 工具调用记录
- 重试计数
- 摘要信息
- 预算或风险标记

真正重要的，不是今天字段有多少，而是先承认并建立一个独立的状态对象。没有这一层，后面所有新增能力都会被塞回函数参数里，整个 Runtime 会越来越难维护。

### 3. 日志与 tracing 接口

第 2 章还不需要把可观测性系统讲完整，但接口意识最好现在就有。

至少要能回答这些问题：

- 调用了哪个模型
- 输入了哪些消息
- 当前第几步
- 这一步返回了什么
- 为什么停止
- 是否异常退出

等到第 6 章再补日志当然也可以，但如果现在完全不留口子，后面接 tracing 时，多半还得再拆一遍执行链。对 Agent 来说，可观测性更像基础设施。因为你调试的从来不只是一句回复，而是一台状态机。

---

## 本章小结

这一章做的事，说到底就是把最小可运行的 Agent 内核先搭出来。

到这里，框架已经具备了最关键的几块骨架：

- 有清晰的版本边界，知道当前不做什么
- 有统一的模型抽象，不和具体厂商绑死
- 有结构化消息，能把上下文当状态来管理
- 有 `step()` 作为最小执行单元
- 有 `run()` 作为面向调用方的执行入口
- 有 `run_loop()` 作为循环骨架
- 有明确退出条件：正常完成、`max_steps`、空结果、异常退出
- 有面向后续扩展的接口预留：工具、状态、日志

它还不是完整的 Agent，也谈不上复杂任务系统。但从这一章开始，你写的已经不是一段临时脚本，而是一条能继续扩展、也能长期维护的执行链。

下一章，我们给这条执行链装上“手”，把工具调用机制接进来，让 Agent 从“能回答”走到“能行动”。
