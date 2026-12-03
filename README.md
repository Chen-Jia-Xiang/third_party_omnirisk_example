# OmniRisk算法复现教程

## 一、项目结构

example_pro/third_party_omnirisk_example/
├── README.md                           构建、配置和使用入口
├── CMakeLists.txt                      catkin 源码空间入口
├── .gitignore                          排除权重、现场配置、日志和缓存
├── omnirisk/                           Python 规划与推理实现
│   ├── omnirisk_node.py                在线规划主节点
│   ├── policy/                         网络、运动基元、状态变换和五次多项式
│   │   └── models/                     网络结构代码
│   ├── config/traj_opt.yaml            候选轨迹几何、运行模式和风险评分参数
│   ├── control_msg/                    轨迹参考消息的 Python 接口
│   ├── perception_sync.py              感知帧时间同步
│   ├── dynamic_inputs.py               动态目标掩码与速度图
│   ├── trajectory_selection.py         候选轨迹选择与切换滞回
│   └── runtime_modes.py                悬停、巡航、避让模式切换
├── m_detector/                         C++ 动态障碍检测与跟踪 ROS 包
│   ├── CMakeLists.txt、package.xml、LICENSE
│   ├── src/、include/                   动态点检测、聚类、跨帧跟踪
│   ├── msg/                            跟踪目标和预测消息
│   ├── config/、launch/、rviz/           检测器配置、独立启动入口和可视化
│   └── test/、cmake/、img/               测试、构建辅助和上游资料
├── sunray_omnirisk_example/            Sunray 适配 ROS 包
│   ├── CMakeLists.txt、package.xml、setup.py
│   ├── launch/                         仿真、真机、回放和公共接线
│   ├── config/                         ROS 话题、检测器与策略配置、仿真覆盖
│   ├── scripts/                        点云配准、策略入口、控制桥和任务脚本
│   ├── src/sunray_omnirisk/             坐标变换、点云、Livox 数据和场景几何
│   ├── src/native/                     深度补全的 C++ 加速实现
│   ├── models -> ../models             为 ROS 入口提供统一的模型访问路径
│   └── test/                           单元测试与 ROS 集成测试
├── tools/
│   ├── sim/                            仿真运行、批量场景、悬停验证与工具测试
│   ├── uav/                            机载检查、真机任务和数据采集
│   ├── replay/                         离线回放、检测器与策略验证、结果汇总
│   └── setup/                          依赖准备、权重校验、TensorRT 构建与校验
├── profiles/
│   ├── hardware.example.yaml           可提交的真机配置模板
│   ├── hardware.local.yaml             现场设备与标定配置，不入 Git
│   └── sunray/                         Sunray 平台配置与仿真机型参数
├── models/
│   ├── models.json                     权重来源、路径和 SHA-256 清单
│   ├── checkpoints/                    部署的 PyTorch 权重
│   └── tensorrt/                     针对目标设备生成的推理引擎，机型不同需要重新生成
└── logs/                               运行记录，不入 Git
    ├── real_uav/<运行编号>/             真机地面测试或实飞的原始记录

## 二、代码拉取

### 1）拉取最新sunray_v2代码

### 2）拉取omnirisk的算法功能包（目前还未加入公司gitee）

https://github.com/Chen-Jia-Xiang/third_party_omnirisk_example

```
cd /home/yundrone/Sunray_v2/example_pro
git clone https://github.com/Chen-Jia-Xiang/third_party_omnirisk_example.git
或git@github.com:Chen-Jia-Xiang/third_party_omnirisk_example.git
两种方式二选一，后者需要提前配置ssh
```



## 三、安装依赖

1）

```
sudo apt-get update
sudo apt-get install -y \
  python3-pip python3-venv python3-dev python3-opencv python3-yaml \
  libopenblas-dev libopenmpi-dev libomp-dev \
  build-essential cmake libeigen3-dev libpcl-dev libopencv-dev libtbb-dev \
  ros-noetic-pcl-ros ros-noetic-eigen-conversions ros-noetic-topic-tools \
  ros-noetic-rostest python3-nose
```

2）运行：bash tools/setup/download_wheels.sh

下载 Jetson 安装包，机载电脑信号好的话可以直接运行下载，否则需要在本地下载好再通过ssh传输过去。

3）安装python环境：

bash tools/setup/install_python.sh

4）检查CPU和GPU能否正常运行模型：

tools/setup/check_model.py

tools/uav/check_runtime.py

第一项打印 `36 finite candidates` 并以 `passed` 结束；第二项打印新机 GPU 名称及 `"passed": true`。

即证明：**本机 Python、权重和 CUDA 推理可用**



## 四、编译

```
cd /home/yundrone/Sunray_v2

OMNI=example_pro/third_party_omnirisk_example

# 确认两个 ROS 包都有源码，且父仓已登记模块；检查通过才开始编译
test -f "$OMNI/m_detector/package.xml" &&
test -f "$OMNI/sunray_omnirisk_example/package.xml" &&
grep -n '^  third_party_omnirisk_example:' tools/build_scripts/modules.yaml &&
./build.sh -y -j 1 third_party_omnirisk_example
```

下面输出正常即代表编译成功

```
rospack find sunray_msgs
rospack find m_detector
rospack find sunray_omnirisk_example
test -x /home/yundrone/Sunray_v2/devel/lib/m_detector/dynfilter && echo "检测器 OK"
test -f /home/yundrone/Sunray_v2/devel/lib/libsunray_omnirisk_depth.so && echo "深度库 OK"
roslaunch --nodes sunray_omnirisk_example replay.launch
```



## 五、接入动捕



## 六、将雷达频率调为20Hz





## 七、接入SO3控制器





## 八、代码运行
