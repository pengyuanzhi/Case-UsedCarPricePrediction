# -*- coding: utf-8 -*-
"""
极致模型训练模块
集成7个不同配置的CatBoost模型 + 智能权重优化
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')


class AdvancedModelTrainer:
    """极致模型训练器"""

    def __init__(self):
        self.models = {}
        self.weights = {}
        self.feature_importance = {}

    def train_diverse_models(self, X_train, y_train, X_val, y_val):
        """
        训练多样化的模型组合
        7个不同配置的CatBoost模型
        """
        print("\n" + "="*60)
        print("Training 12 Diverse CatBoost Models - Target MAE < 350")
        print("="*60)

        # 极致优化 - 12个模型配置，目标MAE < 350
        configs = [
            # 基础模型组
            {
                'name': 'cb_depth7_lr1',
                'params': {
                    'iterations': 20000, 'learning_rate': 0.01, 'depth': 7,
                    'l2_leaf_reg': 3, 'border_count': 128,
                    'loss_function': 'MAE', 'eval_metric': 'MAE',
                    'random_seed': 42, 'od_wait': 100, 'verbose': 100,
                    'grow_policy': 'SymmetricTree'
                }
            },
            {
                'name': 'cb_depth7_lr2',
                'params': {
                    'iterations': 20000, 'learning_rate': 0.008, 'depth': 7,
                    'l2_leaf_reg': 5, 'border_count': 128,
                    'loss_function': 'MAE', 'eval_metric': 'MAE',
                    'random_seed': 43, 'od_wait': 100, 'verbose': 100,
                    'grow_policy': 'SymmetricTree'
                }
            },
            {
                'name': 'cb_depth7_lr3',
                'params': {
                    'iterations': 25000, 'learning_rate': 0.006, 'depth': 7,
                    'l2_leaf_reg': 7, 'border_count': 128,
                    'loss_function': 'MAE', 'eval_metric': 'MAE',
                    'random_seed': 44, 'od_wait': 150, 'verbose': 100,
                    'grow_policy': 'SymmetricTree'
                }
            },
            # 深度模型组
            {
                'name': 'cb_depth9_lr1',
                'params': {
                    'iterations': 15000, 'learning_rate': 0.01, 'depth': 9,
                    'l2_leaf_reg': 3, 'border_count': 128,
                    'loss_function': 'MAE', 'eval_metric': 'MAE',
                    'random_seed': 91, 'od_wait': 100, 'verbose': 100,
                    'grow_policy': 'Depthwise'
                }
            },
            {
                'name': 'cb_depth9_lr2',
                'params': {
                    'iterations': 15000, 'learning_rate': 0.008, 'depth': 9,
                    'l2_leaf_reg': 4, 'border_count': 128,
                    'loss_function': 'MAE', 'eval_metric': 'MAE',
                    'random_seed': 92, 'od_wait': 100, 'verbose': 100,
                    'grow_policy': 'Depthwise'
                }
            },
            {
                'name': 'cb_depth10',
                'params': {
                    'iterations': 12000, 'learning_rate': 0.01, 'depth': 10,
                    'l2_leaf_reg': 3, 'border_count': 128,
                    'loss_function': 'MAE', 'eval_metric': 'MAE',
                    'random_seed': 101, 'od_wait': 80, 'verbose': 100,
                    'grow_policy': 'Depthwise'
                }
            },
            # 浅层模型组
            {
                'name': 'cb_depth5_lr1',
                'params': {
                    'iterations': 25000, 'learning_rate': 0.01, 'depth': 5,
                    'l2_leaf_reg': 10, 'border_count': 128,
                    'loss_function': 'MAE', 'eval_metric': 'MAE',
                    'random_seed': 51, 'od_wait': 150, 'verbose': 100,
                    'grow_policy': 'Lossguide', 'min_data_in_leaf': 5
                }
            },
            {
                'name': 'cb_depth5_lr2',
                'params': {
                    'iterations': 30000, 'learning_rate': 0.006, 'depth': 5,
                    'l2_leaf_reg': 15, 'border_count': 128,
                    'loss_function': 'MAE', 'eval_metric': 'MAE',
                    'random_seed': 52, 'od_wait': 200, 'verbose': 100,
                    'grow_policy': 'Lossguide', 'min_data_in_leaf': 10
                }
            },
            # 不同损失函数
            {
                'name': 'cb_rmse',
                'params': {
                    'iterations': 20000, 'learning_rate': 0.008, 'depth': 7,
                    'l2_leaf_reg': 5, 'border_count': 128,
                    'loss_function': 'RMSE', 'eval_metric': 'MAE',
                    'random_seed': 201, 'od_wait': 100, 'verbose': 100,
                    'grow_policy': 'SymmetricTree'
                }
            },
            {
                'name': 'cb_quantile',
                'params': {
                    'iterations': 20000, 'learning_rate': 0.008, 'depth': 6,
                    'l2_leaf_reg': 5,
                    'loss_function': 'Quantile:alpha=0.5',
                    'eval_metric': 'MAE',
                    'random_seed': 301, 'od_wait': 100, 'verbose': 100
                }
            },
            # 高正则化
            {
                'name': 'cb_high_reg',
                'params': {
                    'iterations': 25000, 'learning_rate': 0.008, 'depth': 6,
                    'l2_leaf_reg': 20, 'border_count': 64,
                    'loss_function': 'MAE', 'eval_metric': 'MAE',
                    'random_seed': 401, 'od_wait': 150, 'verbose': 100
                }
            },
            # 低正则化
            {
                'name': 'cb_low_reg',
                'params': {
                    'iterations': 15000, 'learning_rate': 0.01, 'depth': 8,
                    'l2_leaf_reg': 1, 'border_count': 256,
                    'loss_function': 'MAE', 'eval_metric': 'MAE',
                    'random_seed': 501, 'od_wait': 100, 'verbose': 100
                }
            }
        ]

        models = {}
        predictions = {}
        scores = {}

        # 创建模型保存目录
        import os
        model_dir = '../user_data/models'
        os.makedirs(model_dir, exist_ok=True)

        # 识别分类特征 (字符串类型)
        categorical_features = []
        if isinstance(X_train, pd.DataFrame):
            for i, col in enumerate(X_train.columns):
                if X_train[col].dtype == 'object' or X_train[col].dtype.name == 'category':
                    categorical_features.append(i)

        print(f"Categorical features: {len(categorical_features)}")
        print(f"Models directory: {model_dir}")

        # 检查已存在的模型
        existing_models = []
        for config in configs:
            model_path = os.path.join(model_dir, f"{config['name']}.cbm")
            if os.path.exists(model_path):
                existing_models.append(config['name'])

        if existing_models:
            print(f"\nFound {len(existing_models)} existing models: {', '.join(existing_models)}")

        for idx, config in enumerate(configs, 1):
            model_path = os.path.join(model_dir, f"{config['name']}.cbm")

            # 检查模型是否已存在
            if os.path.exists(model_path):
                print(f"\n[{idx}/{len(configs)}] Loading {config['name']} (already trained)...")
                model = CatBoostRegressor()
                model.load_model(model_path)
                print(f"  ✓ Model loaded: {model_path}")

                # 在验证集上评估
                pred = model.predict(X_val)
                mae = mean_absolute_error(y_val, pred)
                print(f"  MAE: {mae:.2f}")
            else:
                print(f"\n[{idx}/{len(configs)}] Training {config['name']}...")

                model = CatBoostRegressor(**config['params'])

                # 传递分类特征索引
                if categorical_features:
                    model.fit(X_train, y_train, eval_set=(X_val, y_val),
                             use_best_model=True, cat_features=categorical_features)
                else:
                    model.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)

                # 立即保存模型
                model.save_model(model_path)
                print(f"  ✓ Model saved: {model_path}")

                pred = model.predict(X_val)
                mae = mean_absolute_error(y_val, pred)
                print(f"  MAE: {mae:.2f}")

            models[config['name']] = model
            predictions[config['name']] = pred
            scores[config['name']] = mae

        self.models = models

        # 简单平均集成
        ensemble_pred = np.mean(list(predictions.values()), axis=0)
        ensemble_mae = mean_absolute_error(y_val, ensemble_pred)

        print(f"\nSimple Ensemble MAE: {ensemble_mae:.2f}")

        return models, predictions, scores

    def optimize_weights_greedy(self, predictions, y_val):
        """
        贪婪搜索最优权重
        自动找到最佳的模型组合权重
        """
        print("\n" + "="*60)
        print("Optimizing Ensemble Weights (Greedy Search)")
        print("="*60)

        model_names = list(predictions.keys())
        n = len(model_names)
        best_mae = float('inf')
        best_weights = None

        # 贪婪搜索
        weights = np.ones(n) / n  # 初始均匀权重

        for iteration in range(100):
            improved = False

            for i in range(n):
                # 尝试调整第i个模型的权重
                for delta in np.arange(-0.1, 0.11, 0.02):
                    new_weights = weights.copy()
                    new_weights[i] = np.clip(new_weights[i] + delta, 0, 1)

                    # 归一化
                    new_weights = new_weights / new_weights.sum()

                    # 计算MAE
                    ensemble_pred = sum(predictions[name] * new_weights[idx]
                                       for idx, name in enumerate(model_names))
                    mae = mean_absolute_error(y_val, ensemble_pred)

                    if mae < best_mae:
                        best_mae = mae
                        best_weights = new_weights.copy()
                        weights = new_weights.copy()
                        improved = True

            if not improved:
                break

        self.weights = dict(zip(model_names, best_weights))

        print(f"\nOptimal Weights:")
        for name, w in self.weights.items():
            print(f"  {name}: {w:.4f}")

        print(f"\nOptimized Ensemble MAE: {best_mae:.2f}")
        print(f"Improvement: {np.mean(list(predictions.values())) - best_mae:.2f}")

        return best_weights, best_mae

    def predict_ensemble(self, X_test):
        """使用优化后的权重进行集成预测"""
        if not self.models or not self.weights:
            raise ValueError("Models not trained or weights not optimized!")

        print("\nMaking ensemble predictions...")

        predictions = {}
        for name, model in self.models.items():
            pred = model.predict(X_test)
            predictions[name] = pred
            print(f"  {name}: prediction completed")

        # 使用最优权重
        final_pred = sum(predictions[name] * self.weights[name]
                        for name in predictions.keys())

        return final_pred

    def save_models(self, output_dir='../user_data/models'):
        """保存所有模型"""
        print(f"\nSaving models to {output_dir}...")
        import os
        os.makedirs(output_dir, exist_ok=True)

        for name, model in self.models.items():
            model_path = f"{output_dir}/{name}.cbm"
            model.save_model(model_path)
            print(f"  Saved: {model_path}")

        # 保存权重
        weights_path = f"{output_dir}/ensemble_weights.joblib"
        joblib.dump(self.weights, weights_path)
        print(f"  Saved weights: {weights_path}")

        print("All models saved!")

    def load_models(self, model_dir='../user_data/models'):
        """加载所有模型"""
        print(f"\nLoading models from {model_dir}...")

        import os
        self.models = {}

        model_files = [f for f in os.listdir(model_dir) if f.endswith('.cbm')]

        for model_file in model_files:
            model_name = model_file.replace('.cbm', '')
            model_path = os.path.join(model_dir, model_file)

            model = CatBoostRegressor()
            model.load_model(model_path)
            self.models[model_name] = model
            print(f"  Loaded: {model_name}")

        # 加载权重
        weights_path = os.path.join(model_dir, 'ensemble_weights.joblib')
        if os.path.exists(weights_path):
            self.weights = joblib.load(weights_path)
            print(f"  Loaded weights")

        print("All models loaded!")

        return self.models


def main():
    """主函数 - 用于测试"""
    print("Advanced Model Training Module")


if __name__ == "__main__":
    main()
