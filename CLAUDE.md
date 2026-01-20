# CLAUDE.md

此文件为 Claude Code (claude.ai/code) 在本仓库中工作时提供指导。

## 项目概述

这是一个基于机器学习模型（XGBoost、LightGBM、CatBoost）的二手车价格预测项目，使用中国二手车交易数据。项目展示了从探索性数据分析（EDA）到特征工程、模型训练和集成方法的完整数据科学流程。

## 数据格式

- 训练数据：`used_car_train_20200313.csv`
- 测试数据：`used_car_testB_20200421.csv`
- 提交样例：`used_car_sample_submit.csv`
- **文件使用空格作为分隔符** (`sep=' '`)，而非逗号

主要字段包括：
- `SaleID`：唯一标识符
- `price`：目标变量（仅训练数据中有）
- `regDate`、`creatDate`：日期字段，格式为 `YYYYMMDD`
- `name`、`model`、`brand`：车辆标识
- `bodyType`、`fuelType`、`gearbox`、`notRepairedDamage`：分类特征
- `power`、`kilometer`、`v_0` 至 `v_14`：数值特征

## 项目工作流程

### 1. 探索性数据分析 (EDA)
```bash
python view_data.py
```
生成数据理解可视化图表：价格分布、品牌分布、相关性热力图、特征关系图。

### 2. 数据预处理
```bash
python data_preprocessing.py
```
- 处理日期特征（提取年/月/日，计算车龄）
- 处理缺失值
- 对分类特征进行标签编码
- 划分训练集/验证集
- 将处理后的数据保存到 `processed_data/` 目录

### 3. 特征工程（高级）
```bash
python feature_engineering_and_catboost.py
```
这是最全面的流程：
- 创建基于时间的特征（车龄、季节、年均公里数、年龄段）
- 生成车辆特征（缺失值标记、特征交互、异常值检测）
- 构建统计特征（品牌/车型/年龄段价格聚合统计）
- 实现分类变量的频率编码
- 训练支持原生分类特征的 CatBoost 模型
- 保存结果带 `fe_` 前缀

### 4. 模型训练
三个独立的模型训练脚本：

**CatBoost：**
```bash
python train_catboost.py
```
- 使用来自 `data_preprocessing.py` 的预处理数据
- 最佳模型：`processed_data/catboost_model.cbm`
- 输出：`catboost_submit_result.csv`

**LightGBM：**
```bash
python train_lightgbm.py
```
- 使用来自 `data_preprocessing.py` 的预处理数据
- 最佳模型：`processed_data/lightgbm_model.txt`
- 输出：`lightgbm_submit_result.csv`

**XGBoost：**
```bash
python train_xgboost.py
```
- 使用来自 `data_preprocessing.py` 的预处理数据
- 最佳模型：`processed_data/xgboost_model.joblib`
- 输出：`submit_result-xgboost.csv`

### 5. 模型融合
```bash
python model_ensemble.py
```
使用加权平均（默认 50/50）组合 XGBoost 和 LightGBM 预测结果。修改 `ensemble_predictions()` 中的 `weights` 参数可调整模型贡献权重。

### 6. 使用已训练模型预测
```bash
python predict_catboost.py
```
加载训练好的 CatBoost 模型并对测试数据生成预测。正确处理分类特征的 NaN 值。

## 核心架构模式

### 数据流程
1. **原始数据** → **预处理数据** (`data_preprocessing.py`) → **模型训练**
2. **原始数据** → **特征工程** (`feature_engineering_and_catboost.py`) → **CatBoost 训练**

特征工程流程 (`feature_engineering_and_catboost.py`) 是自包含的，执行自己的数据加载和预处理，而单独的模型训练脚本 (`train_*.py`) 期望使用来自 `data_preprocessing.py` 的预处理数据。

### 特征工程策略
高级特征工程方法取得了最佳效果：
- **时间特征**：车龄（天/年）、年龄段、季节性
- **缺失值标记**：数值特征缺失的二进制标记
- **特征交互**：功率/排量比、品牌-车型组合
- **统计特征**：品牌/车型级别的价格统计（均值、中位数、标准差、计数）
- **频率编码**：将高基数分类变量转换为数值
- **异常值处理**：使用 IQR 方法（第5-95百分位）进行截断

### 分类特征处理
CatBoost 原生支持分类特征，处理效果最好。对于 XGBoost/LightGBM：
- 使用标签编码（如 `data_preprocessing.py` 中所示）
- 所有分类特征在训练前必须转换为数值

### 模型性能
根据 `特征工程.md`，特征工程 + CatBoost 取得了最佳结果：
- MAE: 521.15
- RMSE: 1284.19
- R²: 0.9699

## 重要实现细节

### 日期处理
日期以 `YYYYMMDD` 整数/字符串格式存储，需要特殊处理：
```python
data['regDate'] = pd.to_datetime(data['regDate'], format='%Y%m%d', errors='coerce')
```
无效日期将被强制转换为 NaT 并用默认日期填充。

### 防止数据泄露
创建统计特征（品牌/车型价格聚合）时，**仅使用训练数据**计算统计量，然后合并到测试数据。这在 `create_statistical_features()` 中已正确处理。

### 中文字体处理
所有绘图脚本使用：
```python
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
```
这确保中文字符在 matplotlib 图表中正确显示。

## 文件命名规范

- `fe_*.py` / `fe_*.csv` / `fe_*.joblib`：来自特征工程流程的文件
- `*_submit_result.csv`：预测提交文件
- `processed_data/`：所有预处理数据和训练模型的目录
- `.cbm`：CatBoost 模型格式
- `.joblib`：Scikit-learn/XGBoost 序列化模型
- `.txt`：LightGBM 模型格式

## 测试模型变更

修改特征或模型时：
1. 运行特征工程流程：`python feature_engineering_and_catboost.py`
2. 检查模型评估指标（MAE、RMSE、R²）
3. 查看 `fe_catboost_feature_importance.csv` 中的特征重要性
4. 使用 `python predict_catboost.py` 生成新预测

进行集成实验时：
1. 先训练各个模型
2. 在 `model_ensemble.py` 中调整权重
3. 运行集成脚本生成组合预测
