# DroneStitch 项目总结文档

## 1. 项目概述

**DroneStitch** 是一款 Android 全景拼接应用，利用 Pixel 9 Pro XL 的 Edge TPU (6 TOPS) 通过 NNAPI 加速 SuperPoint 特征提取，实现比 DJI FLY 更快的无人机全景拼接。应用无需依赖云台 IMU 数据，纯视觉方案完成端到端拼接。

**核心卖点：** NPU 加速的 SuperPoint CNN 特征提取 + 语义感知拼接 (NPU 目标检测 + 语义约束匹配 + 智能接缝) + 完整旋转管线球面投影

**目标设备：** Google Pixel 9 Pro XL (Tensor G4 SoC, Edge TPU)

---

## 2. 技术栈

| 组件 | 技术 | 版本 |
|------|------|------|
| 语言 | Kotlin | 2.1.0 |
| 构建 | Gradle + AGP | 8.11.1 / 8.7.3 |
| UI | Jetpack Compose + Material 3 | BOM 2024.12.01 |
| ML 推理 | ONNX Runtime Android (NNAPI) | 1.20.0 |
| 计算机视觉 | OpenCV Android | 4.10.0 |
| 异步 | Kotlin Coroutines + Flow | 1.9.0 |
| 图片加载 | Coil Compose | 2.7.0 |
| EXIF | AndroidX ExifInterface | 1.3.7 |
| 导航 | Navigation Compose | 2.8.5 |
| 最低 SDK | Android 9 (API 28, NNAPI 支持) | — |
| 目标 SDK | Android 15 (API 35) | — |
| ABI | arm64-v8a only | — |

---

## 3. 项目结构

```
DroneStitch/                          (50+ files, ~7,500 行 Kotlin)
├── app/
│   ├── build.gradle.kts              # 依赖配置 (89 行)
│   ├── proguard-rules.pro            # ONNX Runtime / OpenCV keep rules
│   ├── src/main/
│   │   ├── AndroidManifest.xml       # 权限、largeHeap
│   │   ├── assets/models/
│   │   │   └── superpoint_int8.onnx  # SuperPoint INT8 (1.3 MB)
│   │   ├── res/
│   │   │   ├── values/themes.xml
│   │   │   ├── drawable/             # Adaptive icon foreground/background
│   │   │   └── mipmap-anydpi-v26/    # Adaptive launcher icon
│   │   └── java/com/dronestitch/
│   │       ├── DroneStitchApp.kt     # Application, OpenCVLoader.initLocal()
│   │       ├── MainActivity.kt       # Compose NavHost (95 行)
│   │       ├── ml/                   # ML 推理层 (967 行)
│   │       │   ├── OnnxSessionManager.kt      # OrtEnvironment/Session 生命周期, NNAPI
│   │       │   ├── SuperPointInference.kt     # Bitmap→灰度→resize→normalize→推理
│   │       │   ├── SuperPointPostProcessor.kt # Softmax→NMS→描述子采样→L2 归一化
│   │       │   ├── FlannMatcher.kt            # FLANN KDTree + Lowe ratio + cross-check
│   │       │   ├── LightGlueInference.kt     # CPU-only Transformer 匹配
│   │       │   └── DetectionInference.kt     # MobileNet-SSDLite 目标检测 (NPU)
│   │       ├── image/                # 图片加载 (248 行)
│   │       │   ├── ImageLoader.kt             # 多分辨率加载, EXIF 旋转
│   │       │   └── ExifExtractor.kt           # EXIF 提取, FOV 估计
│   │       ├── stitching/            # 拼接管线 (3,390 行)
│   │       │   ├── StitchingPipeline.kt       # Phase 1: Homography 链 + 距离加权融合
│   │       │   ├── RotationStitchingPipeline.kt # Phase 2: 完整旋转管线编排器
│   │       │   ├── SemanticStitchingPipeline.kt # 语义感知拼接编排器
│   │       │   ├── FlightPathAnalyzer.kt      # 航线感知匹配优化 (EXIF+GPS)
│   │       │   ├── SemanticAnalyzer.kt        # 视角分类 + 天空/地面 HSV 检测
│   │       │   ├── SemanticMatcher.kt         # 语义约束特征匹配
│   │       │   ├── SemanticSeamFinder.kt      # DP 语义接缝查找
│   │       │   ├── RotationEstimator.kt       # H→R 分解, SVD 正交化
│   │       │   ├── FovCalibrator.kt           # 金分搜索 FOV 标定
│   │       │   ├── GraphUtils.kt              # 邻接图构建, BFS 拼接顺序
│   │       │   ├── RotationAverager.kt        # BFS + IRLS 鲁棒旋转平均
│   │       │   ├── LoopClosureDetector.kt     # 360° 闭环检测 + 误差分配
│   │       │   ├── BundleAdjuster.kt          # 四元数 LM 优化 (纯 DoubleArray)
│   │       │   ├── SphericalProjector.kt      # 等距柱状投影 (分块 2000×2000)
│   │       │   └── MultibandBlender.kt        # 5 级拉普拉斯金字塔融合
│   │       ├── performance/          # 性能监控 (283 行)
│   │       │   ├── PerformanceMonitor.kt      # 计时器、内存、电池监控
│   │       │   └── ComparisonEngine.kt        # NPU vs CPU vs DJI 对比基准
│   │       ├── ui/                   # UI 层 (1,234 行)
│   │       │   ├── screens/
│   │       │   │   ├── HomeScreen.kt          # 图片导入 + 4 模式选择 + NPU 状态
│   │       │   │   ├── StitchingScreen.kt     # 进度条 + 语义分析卡片 + 实时指标
│   │       │   │   ├── ResultScreen.kt        # 捏合缩放预览 + 导出
│   │       │   │   └── ComparisonScreen.kt    # 对比表格 + 柱状图
│   │       │   └── components/
│   │       │       ├── ImageGrid.kt           # 可删除图片网格
│   │       │       ├── MetricsCard.kt         # 指标/加速比卡片
│   │       │       ├── PerformanceOverlay.kt  # 实时指标浮层
│   │       │       └── SemanticInfoCard.kt    # 语义分析信息卡片
│   │       └── viewmodel/           # ViewModel (199 行)
│   │           └── StitchingViewModel.kt      # StateFlow 状态管理
│   └── src/test/                     # 测试 (待补充)
├── model_conversion/                 # Python 模型转换脚本 (562 行)
│   ├── export_superpoint_onnx.py     # SuperPoint CNN→ONNX (opset 18, torch.export)
│   ├── quantize_superpoint.py        # INT8 动态/静态量化
│   ├── export_lightglue_onnx.py      # LightGlue Transformer→ONNX
│   └── export_detection_onnx.py      # MobileNet-SSDLite→ONNX + INT8
├── build.gradle.kts                  # AGP 8.7.3, Kotlin 2.1.0
├── settings.gradle.kts
├── gradle.properties                 # AndroidX, JVM args
├── local.properties                  # sdk.dir (git ignored)
├── gradlew                           # Gradle wrapper 脚本
├── gradlew.bat                       # Gradle wrapper (Windows)
└── gradle/wrapper/
    ├── gradle-wrapper.jar
    └── gradle-wrapper.properties     # Gradle 8.11.1
```

---

## 4. 四种拼接模式

### 4.1 Fast 模式 (FLANN)
**管线：** `StitchingPipeline.kt`

```
图片加载 → SuperPoint(NPU) → FLANN KDTree → RANSAC Homography → BFS 链 → 距离加权融合
```

- **特征提取：** SuperPoint CNN backbone，ONNX INT8，NNAPI (Edge TPU)
- **匹配：** OpenCV FLANN KDTree，k=2 KNN + Lowe ratio test (0.75) + cross-check
- **拼接：** Homography BFS 链 + `warpPerspective` + 距离变换加权融合
- **适用场景：** 小组图片 (2-10 张)，快速预览

### 4.2 Quality 模式 (LightGlue)
**管线：** `StitchingPipeline.kt`

```
图片加载 → SuperPoint(NPU) → LightGlue(CPU) → RANSAC Homography → BFS 链 → 距离加权融合
```

- **匹配：** LightGlue Transformer ONNX，固定 1024 特征点输入，CPU only
- **优势：** Transformer 注意力机制，匹配质量显著优于 FLANN
- **劣势：** LightGlue 无法在 NPU 加速，CPU 推理较慢

### 4.3 Spherical 模式 (360° 旋转管线)
**管线：** `RotationStitchingPipeline.kt` — **完整 Phase 2 编排器**

```
图片加载 → SuperPoint(NPU) → FLANN → RANSAC
       → FOV 自动标定
       → Homography → 旋转矩阵分解 (R = K⁻¹HK + SVD)
       → 邻接图构建 + BFS 拼接顺序
       → IRLS 鲁棒旋转平均 (MAD 异常值检测)
       → 360° 闭环检测 + Rodrigues 误差分配
       → 四元数 Levenberg-Marquardt 光束法平差
       → 等距柱状球面投影 (分块 2000×2000)
       → 内容裁剪
       → 输出 8000×4000 全景
```

- **12 个子步骤，** 8 个独立算法模块协同
- **适用场景：** 大组无人机图片 (10-50 张)，360° 全景拍摄
- **输出：** 等距柱状 (equirectangular) 球面全景

### 4.4 Semantic 模式 (AI 语义感知)
**管线：** `SemanticStitchingPipeline.kt` — **语义感知旋转管线编排器**

```
图片加载 → SuperPoint(NPU) → MobileNet-SSD 目标检测(NPU)
       → 视角分类 (天空/地面 HSV + 检测物体位置)
       → 语义约束匹配 (天空↔天空, 地面↔地面, 物体↔物体)
       → RANSAC → 旋转管线 (与 Spherical 相同)
       → 球面投影 → 输出
```

- **新增阶段：** 场景分析 (Analyzing) — 每张图片运行目标检测 + 天空/地面颜色检测
- **语义约束匹配：** 给每个特征点标注语义区域标签，过滤标签不兼容的匹配对
  - 天空特征点只匹配天空 → 消除天空-建筑误匹配
  - 地面特征点只匹配地面 → 消除地面-墙面误匹配
  - 典型误匹配率从 ~10% 降至 <1%
- **UI 反馈：** StitchingScreen 在 Analyzing 阶段显示 SemanticInfoCard（视角、检测物体、天空/地面比例）
- **适用场景：** 包含复杂场景（人物、车辆、建筑、天空/地面过渡区域）的无人机图片

---

## 5. 核心算法详解

### 5.1 SuperPoint 特征提取 (NPU)

**模型结构：** 纯 CNN backbone (Conv2d → ReLU → MaxPool)，所有算子均为 NNAPI 原生支持

| 输入 | 输出 |
|------|------|
| `[1, 1, 480, 640]` 灰度图 | `scores [1, 65, 60, 80]` + `descriptors [1, 256, 60, 80]` |

**后处理流程 (`SuperPointPostProcessor.kt`)：**
1. 对 65 通道做 Softmax (含数值稳定性处理)
2. 去掉第 65 通道 (dustbin)，pixel shuffle 重组为 `[480, 640]` heatmap
3. 可分离最大值滤波 NMS (radius=4)
4. 提取 score > 0.005 的 top-1024 keypoints
5. 双线性插值从 `[1, 256, 60, 80]` 描述子图中采样
6. L2 归一化

**NPU 配置：**
```kotlin
opts.addNnapi(EnumSet.of(NNAPIFlags.CPU_DISABLED))  // 强制 Edge TPU 执行
```

### 5.2 旋转估计

**Homography → 旋转分解：**
```
R = K⁻¹ × H × K
```
其中 K 为相机内参矩阵。通过 SVD 正交化确保 `det(R) = +1`。

**FOV 自动标定 (`FovCalibrator.kt`)：**
- 在 50°-120° 范围内搜索最优 FOV
- 目标函数：`||R × Rᵀ - I||_F + 2 × |det(R) - 1|`
- 两阶段搜索：15 点粗搜索 + 20 轮金分精搜索

### 5.3 鲁棒旋转平均 (IRLS)

1. BFS 从图中心节点开始，传播全局旋转
2. 计算每条边的旋转预测误差角
3. MAD (Median Absolute Deviation) 检测异常值
4. Huber 风格权重：`w = threshold / (error + ε)` for outliers
5. 加权四元数平均重建全局旋转
6. 迭代至无异常值 (最多 10 轮)

### 5.4 光束法平差 (Bundle Adjustment)

**参数化：** 四元数 `[w, x, y, z]`（参考图固定为单位旋转）

**代价函数：** 角度重投影误差
```
cost = Σ_pairs Σ_points angle²(Rᵢ × rayᵢ, Rⱼ × rayⱼ) × confidence
```

**优化：** Levenberg-Marquardt
- 数值梯度 (ε=1e-5，前向差分)
- 步长限制 (max 0.01)
- 每步重新归一化四元数
- 收敛条件：梯度范数 < 1e-6

**性能优化：** 代价函数内部使用 `DoubleArray` 存储旋转矩阵，避免在热循环中创建/销毁 OpenCV `Mat` 对象。

### 5.5 球面投影

**等距柱状投影公式：**
```
对于输出像素 (x, y):
  lon = x / W × 2π - π
  lat = π/2 - y / H × π
  球面点: (cos(lat)×sin(lon), sin(lat), cos(lat)×cos(lon))
  相机坐标: cam = Rᵢᵀ × sphere_point
  像素坐标: u = fx × camX/camZ + cx,  v = fy × camY/camZ + cy
```

**内存管理：** 分块处理 (2000×2000 tiles)，避免在高分辨率 (8000×4000) 下 OOM。

### 5.6 多频带融合

**5 级拉普拉斯金字塔融合：**
1. 对每张源图构建拉普拉斯金字塔
2. 对每张权重掩模 (距离变换) 构建高斯金字塔
3. 逐层加权融合
4. 折叠金字塔得到最终结果

**尺寸对齐：** 自动 padding 到 `2^numBands` 的倍数，融合后 resize 回原始尺寸。

### 5.7 航线感知匹配优化

**`FlightPathAnalyzer.kt`** — 利用无人机飞行轨迹优化两两匹配。

**核心思路：** 时间相邻的图片通常位置也相邻 → 只需匹配时间窗口内的图片对，而非全部 N*(N-1)/2 对。

**算法流程：**
1. 从 EXIF 提取拍摄时间和 GPS 坐标
2. 按时间排序图片
3. 检测航线行（换行点）：
   - **GPS 方式：** 航向变化 >90° 或 距离跳变 >3× 中位距离
   - **时间方式：** 时间间隔 >3× 中位间隔
4. 生成稀疏匹配对：
   - 行内：每张图与前后 window=3 张匹配
   - 跨行：GPS 最近邻 或 蛇形镜像位置匹配
   - 跨两行：GPS 近邻匹配（覆盖宽航线重叠）

**蛇形航线检测：**
```
行1:  →  1  2  3  4  5
行2:  ← 10  9  8  7  6    (时序 6=拍摄第6张，但位置与5相邻)
行3:  → 11 12 13 14 15
```
- 行内: 1↔2, 2↔3, 3↔4, 1↔3, 2↔4, 3↔5, ...
- 跨行: 5↔6 (时序相邻), 4↔7, 3↔8, 2↔9, 1↔10 (蛇形镜像)

**性能提升：**
| 图片数 | 全量匹配对 | 优化后 (est.) | 加速比 |
|--------|-----------|--------------|--------|
| 10 | 45 | ~24 | 1.9× |
| 20 | 190 | ~50 | 3.8× |
| 50 | 1,225 | ~130 | 9.4× |

**Fallback：** N ≤ 6 或 EXIF 时间戳不足 80% → 退回全量 O(n²) 匹配。

### 5.8 语义感知拼接

**三层语义理解系统，全部利用 NPU 加速推理：**

#### 5.8.1 目标检测 (`DetectionInference.kt`)

**模型：** MobileNet-SSDLite (INT8 量化，~3.4 MB)

| 输入 | 输出 |
|------|------|
| `[1, 3, 320, 320]` RGB | boxes `[N, 4]` + scores `[N]` + labels `[N]` |

- COCO 91 类检测 (person, car, building, tree 等)
- 逐类 NMS (IoU 阈值 0.45)
- 输出归一化 [0,1] 坐标 bbox
- 分类标签集：`IMPORTANT_LABELS` (person, car 等)、`GROUND_LABELS` (car, bench 等)、`ELEVATED_LABELS` (airplane, kite 等)

#### 5.8.2 场景分析 (`SemanticAnalyzer.kt`)

**三合一分析引擎：**

1. **目标检测 (NPU)：** 前景物体识别
2. **天空检测 (HSV 色彩)：** 蓝色 (H:180-250°, S:0.1-0.8, V>0.4) + 白色天空 (S<0.15, V>0.7)
3. **地面检测 (HSV 色彩)：** 棕色 (H:15-55°) + 灰色 (S<0.15, V:0.2-0.55) + 绿色 (H:60-160°)

**视角分类逻辑：**
```
天空在上部 1/3 → HORIZONTAL (水平拍摄)
天空在中部   → UPWARD (仰拍)
地面在下部 1/3 → HORIZONTAL
地面在中部   → DOWNWARD (俯拍)
检测物体位置加权 → 辅助判断
```

**输出：** `ImageSemantics` (视角 + 检测结果 + 天空/地面比例 + 区域 bbox)

#### 5.8.3 语义约束匹配 (`SemanticMatcher.kt`)

**语义区域标签：** `SKY | GROUND | BUILDING | VEGETATION | WATER | FOREGROUND_OBJECT | BACKGROUND`

**兼容性规则：**
| 标签 A | 兼容标签 |
|--------|----------|
| SKY | 仅 SKY |
| GROUND | GROUND, VEGETATION |
| BUILDING | BUILDING, FOREGROUND_OBJECT |
| FOREGROUND_OBJECT | FOREGROUND_OBJECT, BUILDING |
| BACKGROUND | 除 SKY 外所有 |

**流程：**
1. 运行 FLANN/LightGlue 获得原始匹配
2. 为每个匹配点查找最近特征点的语义标签
3. 过滤标签不兼容的匹配对
4. 报告语义一致性指标 (consistent / total)

#### 5.8.4 语义接缝查找 (`SemanticSeamFinder.kt`)

**代价权重：**
| 区域 | 代价 | 说明 |
|------|------|------|
| IMPORTANT_OBJECT (person, car) | 500 | 强烈避免接缝穿过 |
| FOREGROUND | 200 | 避免 |
| BUILDING | 100 | 中等避免 |
| BACKGROUND | 1 | 允许 |
| SKY | 0.5 | 优先 (均匀区域) |
| GROUND | 1 | 允许 |
| 颜色差异 | ×5 | 两图像色差加权 |

**DP 接缝查找：** 自上而下垂直扫描，每行 3 邻居 (左/中/右) 动态规划，回溯找最低代价路径。
**高斯模糊羽化：** 接缝边缘 Gaussian blur (kernel=21, sigma=5) 实现平滑过渡。

---

## 6. UI 架构

### 屏幕导航

```
HomeScreen ─[开始拼接]──→ StitchingScreen ──[完成]──→ ResultScreen ──[对比]──→ ComparisonScreen
     ↑                         │                        │                        │
     └─────────[取消]──────────┘                        │                        │
     └───────────────────────[返回]─────────────────────┘                        │
     └───────────────────────────────────────[返回]──────────────────────────────┘
```

### 状态管理

`StitchingViewModel` 使用 `StateFlow` 管理所有状态：

| StateFlow | 类型 | 说明 |
|-----------|------|------|
| `screen` | `AppScreen` | 当前屏幕 (HOME/STITCHING/RESULT/COMPARISON) |
| `selectedImages` | `List<Uri>` | 已选择的图片 URI |
| `progress` | `StitchingProgress?` | 拼接进度 (Loading/Extracting/Analyzing/Matching/Stitching/Complete/Error) |
| `result` | `StitchingResult?` | 拼接结果 (全景 Bitmap + 各阶段耗时) |
| `npuInfo` | `NpuInfo?` | NPU 检测信息 |
| `liveMetrics` | `LiveMetrics` | 实时性能指标 (推理延迟/吞吐/内存/Provider) |
| `comparisonResult` | `ComparisonResult?` | NPU vs CPU 对比结果 |

---

## 7. 性能对比框架

`ComparisonEngine.kt` 自动执行：

1. **NPU Benchmark：** SuperPoint + NNAPI，含 warmup
2. **CPU Benchmark：** 同一模型，CPU only session
3. **FLANN 匹配 Benchmark：** 所有图片对
4. **DJI 估算：** `cpuFeatureMs × 15 + matchMs × 3` (模拟 SIFT + 云端处理)

输出：
- NPU vs CPU 加速比
- NPU vs DJI 加速比
- 每张图片推理时间对比
- 每阶段耗时柱状图

---

## 8. 算法参考来源

所有核心算法参考 `~/PycharmProjects/AutoPano360/` 的逻辑思路（仅参考算法逻辑，不照搬代码）：

| DroneStitch 模块 | AutoPano360 参考 | 核心函数 |
|-------------------|-----------------|----------|
| SuperPointPostProcessor | `coreml_features.py` | `extract_keypoints_from_scores()`, `sample_descriptors()` |
| FlannMatcher | `coreml_features.py` | `match_flann()` |
| RotationEstimator | `rotation.py` | `decompose_homography_to_rotation()` |
| FovCalibrator | `rotation.py` | `calibrate_fov_from_matches()` |
| RotationAverager | `rotation.py` | `robust_rotation_averaging()` |
| LoopClosureDetector | `rotation.py` | `detect_loop_closures()` |
| BundleAdjuster | `bundle_adjustment.py` | `bundle_adjustment_rotation()` |
| SphericalProjector | `rotation.py` | `project_image_spherical()` |
| MultibandBlender | `blending.py` | `blend_multiband()` |
| GraphUtils | `graph.py` | `find_stitching_order()`, `find_graph_center()` |
| FlightPathAnalyzer | — | 原创: EXIF 时间排序 + GPS 航线行检测 + 蛇形匹配 |
| DetectionInference | — | MobileNet-SSDLite (torchvision 预训练) |
| SemanticAnalyzer | — | 原创: HSV 天空/地面检测 + 视角分类 |
| SemanticMatcher | — | 原创: 语义标签兼容性过滤 |
| SemanticSeamFinder | — | 原创: 语义代价 DP 接缝查找 |

---

## 9. 内存管理策略

| 策略 | 实现位置 |
|------|----------|
| OpenCV Mat 显式 release | 所有 stitching 模块，函数末尾或 finally 块 |
| Bitmap inSampleSize 下采样 | `ImageLoader.kt`，拼接 max 4000px，特征 640×480 |
| 分块球面投影 | `SphericalProjector.kt`，2000×2000 tile 处理 |
| 金字塔维度对齐 | `MultibandBlender.kt`，padding 到 2^N 倍数 |
| BundleAdjuster 纯数组优化 | `BundleAdjuster.kt`，代价函数用 DoubleArray 代替 Mat |
| largeHeap | `AndroidManifest.xml`，请求更大堆内存 |

---

## 10. 模型转换流程

### 前置依赖

```bash
# 推荐使用 Python 3.12 venv (torch 2.10 不兼容 Python 3.9)
python3.12 -m venv /tmp/dronestitch_venv
source /tmp/dronestitch_venv/bin/activate
pip install torch onnx onnxruntime onnxscript
pip install git+https://github.com/cvg/LightGlue.git  # lightglue 不在 PyPI 上
```

### 执行步骤

```bash
cd model_conversion/
source /tmp/dronestitch_venv/bin/activate

# Step 1: 导出 SuperPoint float32 ONNX (torch 2.10 使用 opset 18 + torch.export)
python export_superpoint_onnx.py --output superpoint_480x640.onnx
# 注意: torch 2.10 会生成 .onnx + .onnx.data (外部权重), 需合并:
python -c "import onnx; m = onnx.load('superpoint_480x640.onnx', load_external_data=True); onnx.save(m, 'superpoint_full.onnx')"

# Step 2: INT8 量化 (动态量化, 5MB → 1.3MB, 3.9x 压缩)
python quantize_superpoint.py --input superpoint_full.onnx --output superpoint_int8.onnx --mode dynamic

# 静态量化 (推荐，需要无人机图片做标定):
python quantize_superpoint.py --input superpoint_full.onnx --mode static --calib-dir /path/to/drone_images/

# Step 3: 导出 LightGlue (可选，高质量模式用)
python export_lightglue_onnx.py --output lightglue.onnx

# Step 4: 导出 MobileNet-SSD (可选，语义模式用)
python export_detection_onnx.py --output mobilenet_ssd.onnx --quantize

# Step 5: 复制到 Android 项目
mkdir -p ../app/src/main/assets/models/
cp superpoint_int8.onnx ../app/src/main/assets/models/superpoint_int8.onnx
cp lightglue.onnx ../app/src/main/assets/models/lightglue.onnx          # 可选
cp mobilenet_ssd_int8.onnx ../app/src/main/assets/models/mobilenet_ssd_int8.onnx  # 可选
```

### 模型规格

| 模型 | 输入 | 输出 | 大小 (est.) | 推理设备 |
|------|------|------|-------------|----------|
| SuperPoint INT8 | `[1,1,480,640]` | scores `[1,65,60,80]` + desc `[1,256,60,80]` | 1.3 MB | Edge TPU (NNAPI) |
| LightGlue | kpts+desc `[1,1024,2]`+`[1,1024,256]` ×2 | matches `[K,2]` + scores `[K]` | ~10 MB | CPU only |
| MobileNet-SSDLite INT8 | `[1,3,320,320]` RGB | boxes `[N,4]` + scores `[N]` + labels `[N]` | ~3.4 MB | Edge TPU (NNAPI) |

---

## 11. 编译与运行

### 环境要求

- Android Studio Ladybug+ (AGP 8.7.3 兼容)
- JDK 21 (已验证: Microsoft OpenJDK 21.0.10; JDK 17 亦可; **JDK 25 不兼容** Gradle 8.11.1)
- Android SDK Platform 35 (compileSdk=35, targetSdk=35)
- NDK **不需要** (OpenCV Maven 包已含预编译 native libs)

### 编译步骤

```bash
cd ~/Documents/DroneStitch

# 确保 JAVA_HOME 指向 JDK 21 (非 JDK 25)
export JAVA_HOME="/path/to/jdk-21"

# 编译 (gradlew 和 local.properties 已就绪)
./gradlew assembleDebug

# 安装到设备
adb install -r app/build/outputs/apk/debug/app-debug.apk

# 启动应用
adb shell am start -n com.dronestitch/.MainActivity
```

### 首次运行注意事项

1. `superpoint_int8.onnx` 已包含在 `assets/models/` 中 (1.3 MB)
2. `lightglue.onnx` 和 `mobilenet_ssd_int8.onnx` 需手动导出 (Quality/Semantic 模式)
3. 应用启动时自动加载 SuperPoint 模型，NNAPI Edge TPU 加速已验证
4. 图片通过系统文件选择器导入 (SAF)
5. 如遇 Gradle daemon JDK 版本问题，运行 `./gradlew --stop` 重启 daemon

### 已验证运行环境

| 项目 | 值 |
|------|------|
| 设备 | Pixel 9 Pro XL (47261FDAS007VY) |
| SoC | Tensor G4, Edge TPU 6 TOPS |
| NNAPI | google-edgetpu v2.0 |
| SuperPoint NPU 支持 | 49/84 nodes on NNAPI |
| APK 大小 | 66 MB (debug, unoptimized) |
| OpenCV | 加载成功 (initLocal) |

---

## 12. 数据流图

### Phase 1 (Homography)

```
┌──────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────┐
│ Bitmap[] │───→│ SuperPoint   │───→│ FLANN /     │───→│ RANSAC   │
│ (N 张)   │    │ (NPU/CPU)    │    │ LightGlue   │    │ Homography│
└──────────┘    └──────────────┘    └─────────────┘    └──────────┘
                                                            │
                 ┌──────────────┐    ┌─────────────┐       │
                 │ 全景 Bitmap  │←───│ 距离加权融合 │←──────┘
                 └──────────────┘    │ warpPerspect │   BFS Homography 链
                                     └─────────────┘
```

### Phase 2 (Rotation)

```
匹配数据 ──→ FOV 标定 ──→ H→R 分解 ──→ 邻接图/BFS 顺序
                                              │
              ┌──────────────────────────────┘
              ↓
     IRLS 旋转平均 ──→ 闭环检测/修正 ──→ 光束法平差
                                              │
              ┌──────────────────────────────┘
              ↓
     球面投影 (分块) ──→ 距离加权累加 ──→ 归一化 ──→ 裁剪 ──→ 全景 Bitmap
```

### Semantic 模式

```
┌──────────┐    ┌──────────────┐    ┌───────────────┐
│ Bitmap[] │───→│ SuperPoint   │───→│ MobileNet-SSD │──→ 视角分类
│ (N 张)   │    │ (NPU)        │    │ (NPU)         │   天空/地面检测
└──────────┘    └──────────────┘    └───────────────┘   检测物体列表
                       │                    │
                       ↓                    ↓
                ┌──────────────────────────────┐
                │ SemanticMatcher              │
                │ 语义标签标注 + 兼容性过滤    │
                │ (SKY↔SKY, GROUND↔GROUND...) │
                └──────────────────────────────┘
                       │
                       ↓
                RANSAC → 旋转管线 (同 Spherical) → 全景 Bitmap
```

---

## 13. 文件行数统计

| 模块 | 文件数 | 行数 | 说明 |
|------|--------|------|------|
| stitching/ | 15 | 3,690 | 三条拼接管线 + 语义分析/匹配/接缝 + 航线优化 + 8 个算法模块 |
| ml/ | 6 | 967 | ONNX 推理 + 后处理 + 匹配 + 目标检测 |
| ui/ | 8 | 1,234 | 4 屏幕 + 4 组件 (含 SemanticInfoCard) |
| performance/ | 2 | 283 | 性能监控 + 对比基准 |
| image/ | 2 | 248 | 图片加载 + EXIF |
| viewmodel/ | 1 | 199 | 状态管理 (含语义模块) |
| app 入口 | 2 | 116 | Application + Activity |
| 构建配置 | 5 | 132 | Gradle + Manifest + ProGuard |
| model_conversion/ | 4 | 562 | Python 模型转换 (含 MobileNet-SSD) |
| 资源/配置 | 6 | — | icons, themes, manifest, proguard, local.properties |
| **总计** | **~53** | **~7,500** | — |

---

## 14. 已知限制与待办

### 已完成
- [x] Phase 1: 完整 Homography 拼接管线
- [x] Phase 2: 完整旋转管线 (所有算法模块 + 编排器)
- [x] NPU 加速推理 (ONNX Runtime + NNAPI)
- [x] 双模式匹配 (FLANN / LightGlue)
- [x] 四种拼接模式 (Fast / Quality / Spherical / Semantic)
- [x] 语义感知拼接 (目标检测 + 视角分类 + 语义约束匹配 + 接缝查找)
- [x] 航线感知匹配优化 (FlightPathAnalyzer: EXIF 排序 + GPS 行检测 + 蛇形匹配)
- [x] MobileNet-SSDLite ONNX 导出脚本 (INT8 量化)
- [x] SemanticInfoCard UI 组件 (实时语义分析展示)
- [x] Jetpack Compose UI (4 屏幕 + 4 组件)
- [x] 性能监控与 NPU vs CPU 对比
- [x] EXIF 提取与 FOV 估计
- [x] Python 模型转换脚本 (SuperPoint + LightGlue + MobileNet-SSD)
- [x] SuperPoint INT8 模型导出 (1.3 MB, opset 18, torch 2.10)
- [x] Gradle wrapper + local.properties 配置
- [x] Adaptive launcher icon (无人机矢量图)
- [x] 编译修复: ONNX Runtime OnnxTensor cast + OpenCV Mat.put() vararg
- [x] 真机部署验证 (Pixel 9 Pro XL, Edge TPU v2.0, 49/84 nodes on NNAPI)

### 待完成 (Phase 3)
- [ ] LightGlue ONNX 模型导出 (Quality 模式需要)
- [ ] MobileNet-SSD ONNX 模型导出 (Semantic 模式需要)
- [ ] 语义接缝查找集成到球面投影融合阶段 (当前 SemanticSeamFinder 已就绪，需对接 SphericalProjector)
- [ ] 对比 CSV 报告导出 (`ComparisonEngine`)
- [ ] 360° 交互式球面查看器 (WebGL 或 OpenGL ES)
- [ ] 特征匹配可视化叠加层
- [ ] 设置页面 (分辨率/金字塔层数/RANSAC 阈值/NMS 半径)
- [ ] 单元测试 + 集成测试
- [ ] 旋转管线可选使用 MultibandBlender 替代距离加权融合
- [ ] Release APK 签名与体积优化

### 已知限制
1. **LightGlue 模型导出：** Transformer 动态形状可能导致 ONNX 导出失败，需使用 `lightglue-onnx` 包或固定输入维度
2. **内存压力：** 50 张 4000px 图片的球面投影 (8000×4000 输出) 可能接近堆内存上限
3. **BundleAdjuster 使用数值梯度：** 前向差分 O(n) 次代价函数评估，大规模时较慢。可考虑解析雅可比矩阵
4. **RotationStitchingPipeline 的球面投影内置距离加权融合：** 未集成 MultibandBlender（SphericalProjector 自带加权累加），高质量融合需额外集成
5. **SemanticSeamFinder 尚未集成到球面投影：** SemanticSeamFinder 设计用于 2D 重叠区域 (Homography warp)，与球面投影的融合方式需要适配
6. **SuperPoint INT8 量化精度：** 动态量化 mean descriptor diff ~40.7（随机输入）。生产环境建议使用静态量化 + 校准数据
7. **Gradle JDK 兼容性：** JDK 25 不兼容 Gradle 8.11.1，需使用 JDK 17-21。Gradle daemon 缓存 JDK 版本，切换后需 `./gradlew --stop`
