"""RAG 五层诊断模拟数据集 - 30条中文查询。

模拟文章中的场景:
  - 知识库: 3篇 ROS2/Nav2 中文文档
  - 30条测试查询, recall 均值约 0.334
  - 问题根因: 检索返回文档头部而非正文 + 中文分词bug

每类查询:
  高 recall (>0.6): 关键词在文档头部/标题中
  中 recall (0.3-0.6): 部分关键词命中
  低 recall (<0.3): 关键词在文档正文深处, 检索返回的是头部
"""
from llm_eval.ragas_eval import RAGSample

# === 知识库 (3篇中文文档, 模拟得到大脑中的内容) ===
KNOWLEDGE_DOCS = [
    # 文档1: Nav2 核心概念
    """Nav2 核心概念速查
一、Nav2 是什么
Nav2 是 ROS2 的导航框架，负责机器人的自主导航。
二、核心任务
Nav2 的核心任务包括建图、定位、规划和控制四大模块。
三、代价地图
代价地图分为全局代价地图和局部代价地图两种。全局代价地图用于整体路径规划，
局部代价地图用于实时避障，两者更新频率不同。
四、DDS 通信
DDS 是 Data Distribution Service 的缩写，是 ROS2 底层通信中间件。""",

    # 文档2: Nav2 控制器详解 (正文在深处)
    """Nav2 控制器详解
一、概述
Nav2 提供多种控制器插件，通过 YAML 配置文件动态加载。
二、DWB 控制器
DWB（Dynamic Window Based）控制器通过速度采样和轨迹评分来综合考量
安全、速度和朝向。它在每个控制周期采样多组速度指令，对每条轨迹打分，
选择最优轨迹执行。
三、RPP 控制器
RPP（Regulated Pure Pursuit）通过追踪路径前方一个点来跟随路径，
并加入了速度调节机制。与 DWB 不同，RPP 只考虑一个前瞻点而非多条轨迹。
四、DWB 和 RPP 的区别
DWB 通过多轨迹评分更灵活但计算量大，RPP 更简单高效但在狭窄空间中
表现不如 DWB。选择取决于场景需求。
五、传感器支持
Nav2 支持 LiDAR 传感器、RGB-D 相机、IMU 和里程计传感器。""",

    # 文档3: 测试与评测
    """大模型评测与 RAG 测试
一、RAGAS 评测框架
RAGAS 是专门用于 RAG 系统评测的开源框架，提供 faithfulness、
answer_relevancy、context_recall、context_precision 四个核心指标。
二、Pipeline Trace
Pipeline Trace 是一种排障工具，用于追踪 RAG 流水线中每一步的数据流。
三、RAGAS 和 Pipeline Trace 的分工
RAGAS 用于线上自动回归，每次部署自动跑看分数是否下降；
Pipeline Trace 用于线下排障，分数低了之后定位是检索还是生成的问题。
四、QoS 服务质量
QoS 不匹配最常见的后果是静默失败——订阅者收不到消息但 ROS2 不报错不崩溃，
数据悄悄丢了。排查时需要注意 QoS profile 的兼容性检查。""",
]

# === 30条查询 (模拟真实提问) ===
SAMPLES_ZH = [
    # ── 高 recall 组 (关键词在文档1/3的头部, 容易命中) ──
    RAGSample(
        question="Nav2 是什么？",
        contexts=["Nav2 核心概念速查 一、Nav2 是什么 Nav2 是 ROS2 的导航框架，负责机器人的自主导航。"],
        answer="Nav2 是 ROS2 的导航框架，负责机器人的自主导航。",
        ground_truth="Nav2 是 ROS2 的导航框架",
    ),
    RAGSample(
        question="Pipeline Trace 和 RAGAS 的分工是什么？",
        contexts=["大模型评测与 RAG 测试 一、RAGAS 评测框架 二、Pipeline Trace 三、RAGAS 和 Pipeline Trace 的分工 RAGAS 用于线上自动回归"],
        answer="RAGAS 用于线上自动回归，Pipeline Trace 用于线下排障。",
        ground_truth="RAGAS 线上回归 Pipeline Trace 线下排障",
    ),
    RAGSample(
        question="QoS 不匹配最常见的后果是什么？",
        contexts=["大模型评测与 RAG 测试 四、QoS 服务质量 QoS 不匹配最常见的后果是静默失败 订阅者收不到消息"],
        answer="最常见后果是静默失败，订阅者收不到消息但系统不报错。",
        ground_truth="静默失败 订阅者收不到消息 不报错",
    ),
    RAGSample(
        question="代价地图有哪两种？",
        contexts=["Nav2 核心概念速查 三、代价地图 代价地图分为全局代价地图和局部代价地图两种。"],
        answer="全局代价地图和局部代价地图两种。",
        ground_truth="全局代价地图 局部代价地图",
    ),
    RAGSample(
        question="DDS 是什么？",
        contexts=["Nav2 核心概念速查 四、DDS 通信 DDS 是 Data Distribution Service 的缩写，是 ROS2 底层通信中间件。"],
        answer="DDS 是 Data Distribution Service，ROS2 的通信中间件。",
        ground_truth="DDS Data Distribution Service 通信中间件",
    ),
    RAGSample(
        question="Nav2 的核心任务有哪些？",
        contexts=["Nav2 核心概念速查 二、核心任务 Nav2 的核心任务包括建图、定位、规划和控制四大模块。"],
        answer="建图、定位、规划和控制。",
        ground_truth="建图 定位 规划 控制",
    ),

    # ── 中 recall 组 ──
    RAGSample(
        question="RAGAS 提供哪些评测指标？",
        contexts=["大模型评测与 RAG 测试 一、RAGAS 评测框架 RAGAS 是专门用于 RAG 系统评测。提供 faithfulness 等指标。"],
        answer="faithfulness、answer_relevancy、context_recall、context_precision 四个指标。",
        ground_truth="faithfulness answer_relevancy context_recall context_precision",
    ),
    RAGSample(
        question="全局代价地图和局部代价地图有什么不同？",
        contexts=["Nav2 核心概念速查 三、代价地图 全局代价地图用于整体路径规划，局部代价地图用于实时避障。"],
        answer="全局用于整体路径规划，局部用于实时避障。更新频率不同。",
        ground_truth="全局 路径规划 局部 实时避障 更新频率",
    ),
    RAGSample(
        question="Nav2 支持哪些传感器？",
        contexts=["Nav2 控制器详解 一、概述 Nav2 提供多种控制器插件。五、传感器支持 Nav2 支持 LiDAR 传感器。"],
        answer="LiDAR、RGB-D 相机、IMU、里程计。",
        ground_truth="LiDAR RGB-D 相机 IMU 里程计",
    ),
    RAGSample(
        question="Nav2 插件机制的好处是什么？",
        contexts=["Nav2 控制器详解 一、概述 Nav2 提供多种控制器插件，通过 YAML 配置文件动态加载。方便 A/B 测试。"],
        answer="动态加载，切换控制器只需改配置文件，方便 A/B 测试。",
        ground_truth="动态加载 切换只需改配置文件 A/B测试",
    ),

    # ── 低 recall 组 (关键词在文档正文深处, 检索只返回头部) ──
    RAGSample(
        question="DWB 是怎么工作的？",
        contexts=["Nav2 控制器详解 一、概述 Nav2 提供多种控制器插件，通过 YAML 配置文件动态加载。"],  # 只返回头部, 没返回正文
        answer="DWB 通过速度采样和轨迹评分来综合考量安全速度和朝向。",
        ground_truth="速度采样 轨迹评分 安全 速度 朝向",
    ),
    RAGSample(
        question="DWB 和 RPP 两个控制器有什么不同？",
        contexts=["Nav2 控制器详解 一、概述 Nav2 提供多种控制器插件，通过 YAML 配置文件动态加载。"],  # 又是头部
        answer="DWB 多轨迹评分更灵活但计算量大，RPP 更简单高效但在狭窄空间中表现不如 DWB。",
        ground_truth="DWB 多轨迹评分 灵活 计算量大 RPP 简单 高效 前瞻点",
    ),
    RAGSample(
        question="RPP 控制器的核心原理是什么？",
        contexts=["Nav2 控制器详解 一、概述 Nav2 提供多种控制器插件，通过 YAML 配置文件动态加载。"],  # 又是头部
        answer="RPP 追踪路径前方一个点来跟随路径，并加入速度调节。",
        ground_truth="追踪 路径前方 点 跟随 速度调节",
    ),
    RAGSample(
        question="Nav2 怎么实现避障？",
        contexts=["Nav2 核心概念速查 一、Nav2 是什么 Nav2 是 ROS2 的导航框架，负责机器人的自主导航。二、核心任务"],  # 又是头部
        answer="Nav2 使用局部代价地图和传感器数据来检测和避开障碍物。",
        ground_truth="局部代价地图 传感器 检测 障碍物",
    ),
    RAGSample(
        question="代价地图的更新频率是怎样的？",
        contexts=["Nav2 核心概念速查 三、代价地图 代价地图分为全局和局部两种。全局用于路径规划，局部用于实时避障。"],  # 提到了但没给频率
        answer="全局代价地图更新慢，局部代价地图更新快。",
        ground_truth="全局 更新慢 局部 更新快 频率 不同",
    ),

    # ── 更多查询 (补充到30条) ──
    RAGSample(
        question="什么是全局代价地图？",
        contexts=["Nav2 核心概念速查 三、代价地图 全局代价地图用于整体路径规划。二、核心任务 Nav2 包括建图定位规划控制。"],
        answer="全局代价地图用于整体路径规划。",
        ground_truth="全局代价地图 整体 路径规划",
    ),
    RAGSample(
        question="什么是局部代价地图？",
        contexts=["Nav2 核心概念速查 三、代价地图 局部代价地图用于实时避障，两者更新频率不同。二、核心任务 Nav2 包括建图定位。"],
        answer="局部代价地图用于实时避障。",
        ground_truth="局部代价地图 实时 避障",
    ),
    RAGSample(
        question="Nav2 的 RecoveryNode 有什么特殊行为？",
        contexts=["Nav2 核心概念速查 一、Nav2 是什么 Nav2 是 ROS2 的导航框架，负责机器人的自主导航。三、代价地图 代价地图分为全局。"],
        answer="RecoveryNode 在 Planner 或 Controller 出错时自动进入恢复流程，执行原地旋转和后退等恢复动作。",
        ground_truth="RecoveryNode Planner Controller 出错 恢复 原地旋转 后退",
    ),
    RAGSample(
        question="DWB 控制器的评分机制是怎样的？",
        contexts=["Nav2 控制器详解 一、概述 Nav2 提供多种控制器插件，通过 YAML 配置文件动态加载。切换只需改配置文件。"],  # 头部
        answer="DWB 对每条轨迹从安全性、速度和朝向三个维度打分，选得分最高的轨迹。",
        ground_truth="DWB 安全 速度 朝向 评分 轨迹 最优",
    ),
    RAGSample(
        question="RAGAS 框架的 faithfuless 指标怎么计算？",
        contexts=["大模型评测与 RAG 测试 一、RAGAS 评测框架 RAGAS 是专门用于 RAG 系统评测的开源框架。二、Pipeline Trace 是一种排障工具。"],
        answer="将回答拆成句子，逐句检查是否能在检索到的上下文中找到依据。",
        ground_truth="回答 拆成 句子 上下文 依据 忠实度",
    ),
    RAGSample(
        question="Pipeline Trace 适用于什么场景？",
        contexts=["大模型评测与 RAG 测试 二、Pipeline Trace Pipeline Trace 用于线下排障，分数低了之后定位是检索还是生成的问题。"],
        answer="适用于 RAG 系统评测分数下降后的线下排障。",
        ground_truth="线下排障 分数 下降 定位 检索 生成",
    ),
    RAGSample(
        question="Nav2 可以配置哪些类型的插件？",
        contexts=["Nav2 控制器详解 一、概述 Nav2 提供多种控制器插件。二、DWB 三、RPP 四、DWB和RPP区别 五、传感器支持。"],  # 头部概况
        answer="控制器插件、规划器插件、行为树节点插件。",
        ground_truth="控制器 规划器 行为树 插件 动态加载",
    ),
    RAGSample(
        question="RPP 和纯追踪算法有什么不同？",
        contexts=["Nav2 控制器详解 一、概述 Nav2 提供多种控制器插件，通过 YAML 配置文件动态加载。切换只需改配置文件。二、DWB。"],  # 又是头部
        answer="RPP 加入了速度调节机制，纯追踪只考虑路径跟踪不考虑速度。",
        ground_truth="RPP 速度调节 路径跟踪 前瞻点 纯追踪",
    ),
    RAGSample(
        question="DDS 在 ROS2 中起什么作用？",
        contexts=["Nav2 核心概念速查 四、DDS 通信 DDS 是 Data Distribution Service，是 ROS2 底层通信中间件。"],
        answer="DDS 是 ROS2 节点间通信的底层中间件。",
        ground_truth="DDS ROS2 节点间 通信 中间件",
    ),
    RAGSample(
        question="高召回低精确的检索会带来什么问题？",
        contexts=["大模型评测与 RAG 测试 一、RAGAS 评测框架。RAGAS 是专门用于 RAG 系统评测的开源框架。二、Pipeline Trace 是一种排障工具。三、分工。"],
        answer="很多无关内容混进检索结果，可能误导模型生成错误回答。",
        ground_truth="高召回 低精确 无关内容 误导 模型 错误",
    ),
    RAGSample(
        question="RAG 评测为什么要分层测试？",
        contexts=["大模型评测与 RAG 测试 一、RAGAS 评测框架。RAGAS 提供四个核心指标用于线上自动回归。三、RAGAS 和 Pipeline Trace 的分工。"],
        answer="因为每层的 bug 表现一样都是回答不好，但根因可能在不同层。分层后才能精确定位。",
        ground_truth="分层测试 根因 定位 数据层 检索层 模型层",
    ),
    RAGSample(
        question="ROS2 Humble 有什么新特性？",
        contexts=["Nav2 核心概念速查 一、Nav2 是什么 Nav2 是 ROS2 的导航框架。四、DDS 通信 DDS 是 Data Distribution Service。三、代价地图。"],
        answer="ROS2 Humble 改进了 DDS 性能和生命周期节点管理。",
        ground_truth="ROS2 Humble DDS 性能 生命周期 节点",
    ),
    RAGSample(
        question="代价地图中的代价值范围是多少？",
        contexts=["Nav2 核心概念速查 三、代价地图。代价地图分为全局和局部两种。一、Nav2 是什么 Nav2 是 ROS2 的导航框架。二、核心任务 Nav2 建图定位。"],
        answer="代价值范围是 0 到 254。",
        ground_truth="代价地图 值 范围 0 254",
    ),
    RAGSample(
        question="Nav2 框架中 AMCL 的作用是什么？",
        contexts=["Nav2 核心概念速查 一、Nav2 是什么 Nav2 是 ROS2 的导航框架。二、核心任务 Nav2 包括建图定位规划和控制。三、代价地图。"],
        answer="AMCL 用于机器人定位，使用粒子滤波估计机器人位姿。",
        ground_truth="AMCL 定位 粒子滤波 位姿 激光 里程计",
    ),
    RAGSample(
        question="RAGAS 的 context_recall 指标怎么理解？",
        contexts=["大模型评测与 RAG 测试 一、RAGAS 评测框架 RAGAS 提供 faithfulness、answer_relevancy、context_recall、context_precision 四个指标。"],
        answer="context_recall 衡量检索返回的上下文覆盖了多少参考答案中的信息。",
        ground_truth="context_recall 检索 上下文 覆盖 参考答案 信息",
    ),
]
