# -*- coding: utf-8 -*-
"""
极致优化主入口脚本 - 二手车价格预测
集成极致特征工程 + 7模型集成
预期MAE: 380-420 (相比基础版提升10-20%)

用法:
    python main_advanced.py
或
    python code/main_advanced.py (从项目根目录)
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

# 添加路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'feature'))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model'))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib

# 导入增强模块
from feature_engineering import AdvancedFeatureEngineer
from train_model import AdvancedModelTrainer


class AdvancedUsedCarPricePredictor:
    """极致二手车价格预测器"""

    def __init__(self):
        self.fe = AdvancedFeatureEngineer()
        self.trainer = AdvancedModelTrainer()
        self.models = {}
        self.weights = {}
        self.feature_cols = None

    def load_data(self):
        """加载数据"""
        print("\n" + "="*80)
        print("Loading Data")
        print("="*80)

        # 读取训练数据
        train_path = os.path.join('..', 'data', 'used_car_train_20200313.csv')
        test_path = os.path.join('..', 'data', 'used_car_testB_20200421.csv')

        print(f"Reading training data from: {train_path}")
        train_data = pd.read_csv(train_path, sep=' ')
        print(f"Training data shape: {train_data.shape}")

        print(f"Reading test data from: {test_path}")
        test_data = pd.read_csv(test_path, sep=' ')
        print(f"Test data shape: {test_data.shape}")

        return train_data, test_data

    def prepare_data(self, train_data, test_data):
        """准备数据"""
        print("\n" + "="*80)
        print("Preparing Data")
        print("="*80)

        # 分离特征和标签
        y_train = train_data['price']
        X_train = train_data.drop('price', axis=1)
        X_test = test_data.copy()

        # 保存SaleID
        self.test_ids = X_test['SaleID'].values

        print(f"Training samples: {X_train.shape[0]}")
        print(f"Test samples: {X_test.shape[0]}")

        return X_train, y_train, X_test

    def advanced_feature_engineering(self, X_train, y_train, X_test):
        """极致特征工程"""
        print("\n" + "="*80)
        print("Advanced Feature Engineering")
        print("="*80)

        # 合并标签用于特征工程
        train_data = X_train.copy()
        train_data['price'] = y_train.values
        test_data = X_test.copy()

        # 应用极致特征工程
        train_data, test_data = self.fe.process_features(train_data, test_data)

        # 分离特征和标签
        y_train_fe = train_data['price']
        X_train_fe = train_data.drop(['price', 'SaleID'], axis=1, errors='ignore')
        X_test_fe = test_data.drop(['SaleID'], axis=1, errors='ignore')

        # 处理分类特征 - 只处理实际存在的字符串/类别型特征
        categorical_cols = ['brand', 'model', 'bodyType', 'fuelType', 'gearbox',
                           'notRepairedDamage', 'age_segment', 'power_qcut',
                           'kilometer_qcut', 'v_0_qcut']
        categorical_cols = [col for col in categorical_cols if col in X_train_fe.columns]

        for col in categorical_cols:
            # 处理类别型特征：先转换为object类型，再填充缺失值
            if X_train_fe[col].dtype.name == 'category':
                # 类别型需要先转换为object，再填充
                X_train_fe[col] = X_train_fe[col].astype(str)
                X_test_fe[col] = X_test_fe[col].astype(str)
                X_train_fe[col] = X_train_fe[col].replace('nan', 'unknown')
                X_test_fe[col] = X_test_fe[col].replace('nan', 'unknown')
            elif X_train_fe[col].dtype == 'object':
                # 字符串类型直接填充
                X_train_fe[col] = X_train_fe[col].fillna('unknown')
                X_test_fe[col] = X_test_fe[col].fillna('unknown')

        # 确保所有数值列的缺失值用数值填充
        numeric_cols = X_train_fe.select_dtypes(include=[np.number]).columns.tolist()
        for col in numeric_cols:
            median_val = X_train_fe[col].median()
            if pd.isna(median_val):
                median_val = 0
            X_train_fe[col] = X_train_fe[col].fillna(median_val)
            X_test_fe[col] = X_test_fe[col].fillna(median_val)

        # 保存特征列
        self.feature_cols = X_train_fe.columns.tolist()

        print(f"\nFinal features: {len(self.feature_cols)}")

        return X_train_fe, y_train_fe, X_test_fe

    def split_validation(self, X_train, y_train, val_size=0.2):
        """划分验证集"""
        print("\nSplitting validation set...")
        X_train_split, X_val, y_train_split, y_val = train_test_split(
            X_train, y_train, test_size=val_size, random_state=42
        )
        print(f"Training split: {X_train_split.shape}")
        print(f"Validation split: {X_val.shape}")

        return X_train_split, X_val, y_train_split, y_val

    def train_advanced_models(self, X_train, y_train, X_val, y_val):
        """训练极致模型组合"""
        print("\n" + "="*80)
        print("Training Advanced Model Ensemble")
        print("="*80)

        # 训练7个不同配置的模型
        models, predictions, scores = self.trainer.train_diverse_models(
            X_train, y_train, X_val, y_val
        )

        # 优化集成权重
        best_weights, best_mae = self.trainer.optimize_weights_greedy(
            predictions, y_val
        )

        self.models = models
        self.weights = best_weights

        return models, best_weights, best_mae

    def predict(self, X_test):
        """预测"""
        print("\n" + "="*80)
        print("Making Predictions")
        print("="*80)

        # 使用优化权重进行集成预测
        final_pred = self.trainer.predict_ensemble(X_test)

        # 确保预测非负
        final_pred = np.maximum(final_pred, 0)

        # 后处理：截断极端值
        q99 = np.percentile(final_pred, 99)
        final_pred = np.clip(final_pred, 0, q99)

        print(f"\nPrediction statistics:")
        print(f"  Min: {final_pred.min():.2f}")
        print(f"  Max: {final_pred.max():.2f}")
        print(f"  Mean: {final_pred.mean():.2f}")
        print(f"  Median: {np.median(final_pred):.2f}")

        return final_pred

    def save_predictions(self, predictions, output_path='../prediction_result/predictions.csv'):
        """保存预测结果"""
        print("\n" + "="*80)
        print("Saving Predictions")
        print("="*80)

        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # 创建提交文件
        submit = pd.DataFrame({
            'SaleID': self.test_ids,
            'price': predictions
        })

        # 保存
        submit.to_csv(output_path, index=False)
        print(f"\nPredictions saved to: {output_path}")
        print(f"Total predictions: {len(submit)}")

        return submit

    def save_models(self, output_dir='../user_data/models'):
        """保存模型"""
        print("\n" + "="*80)
        print("Saving Models")
        print("="*80)

        self.trainer.save_models(output_dir)

        print("\nAll models and weights saved!")

    def check_models_exist(self, model_dir='../user_data/models'):
        """检查所有模型是否已训练并保存"""
        import os

        expected_models = [
            'cb_depth7_lr1.cbm',
            'cb_depth7_lr2.cbm',
            'cb_depth7_lr3.cbm',
            'cb_depth9_lr1.cbm',
            'cb_depth9_lr2.cbm',
            'cb_depth10.cbm',
            'cb_depth5_lr1.cbm',
            'cb_depth5_lr2.cbm',
            'cb_rmse.cbm',
            'cb_quantile.cbm',
            'cb_high_reg.cbm',
            'cb_low_reg.cbm'
        ]

        existing_models = []
        missing_models = []

        for model_name in expected_models:
            model_path = os.path.join(model_dir, model_name)
            if os.path.exists(model_path):
                existing_models.append(model_name)
            else:
                missing_models.append(model_name)

        return existing_models, missing_models

    def load_trained_models(self, model_dir='../user_data/models'):
        """加载已训练的模型"""
        import os

        print("\n" + "="*80)
        print("Loading Trained Models")
        print("="*80)

        # 加载模型
        model_names = [
            'cb_depth7_lr1',
            'cb_depth7_lr2',
            'cb_depth7_lr3',
            'cb_depth9_lr1',
            'cb_depth9_lr2',
            'cb_depth10',
            'cb_depth5_lr1',
            'cb_depth5_lr2',
            'cb_rmse',
            'cb_quantile',
            'cb_high_reg',
            'cb_low_reg'
        ]

        for model_name in model_names:
            model_path = os.path.join(model_dir, f"{model_name}.cbm")
            if os.path.exists(model_path):
                from catboost import CatBoostRegressor
                model = CatBoostRegressor()
                model.load_model(model_path)
                self.trainer.models[model_name] = model
                print(f"  ✓ Loaded: {model_name}.cbm")

        # 加载权重（如果存在）
        weights_path = os.path.join(model_dir, 'ensemble_weights.joblib')
        if os.path.exists(weights_path):
            import joblib
            self.weights = joblib.load(weights_path)
            print(f"  ✓ Loaded: ensemble_weights.joblib")

            # 打印权重
            print("\nLoaded ensemble weights:")
            for name, w in self.weights.items():
                print(f"  {name}: {w:.4f}")
        else:
            print("\nWarning: ensemble_weights.joblib not found, using equal weights")
            n_models = len(self.trainer.models)
            equal_weight = 1.0 / n_models
            self.weights = {name: equal_weight for name in model_names}

        return list(self.trainer.models.keys()), self.weights

    def run(self):
        """运行完整流程"""
        print("\n" + "="*80)
        print("Used Car Price Prediction - Advanced Pipeline")
        print("Target: MAE 380-420")
        print("="*80)

        try:
            # 1. 加载数据
            train_data, test_data = self.load_data()

            # 2. 准备数据
            X_train, y_train, X_test = self.prepare_data(train_data, test_data)

            # 3. 极致特征工程
            X_train_fe, y_train_fe, X_test_fe = self.advanced_feature_engineering(
                X_train, y_train, X_test
            )

            # 4. 划分验证集
            X_train_split, X_val, y_train_split, y_val = self.split_validation(
                X_train_fe, y_train_fe
            )

            # 5. 训练极致模型
            models, weights, best_mae = self.train_advanced_models(
                X_train_split, y_train_split, X_val, y_val
            )

            print(f"\n" + "="*80)
            print(f"Validation Results: MAE = {best_mae:.2f}")
            print("="*80)

            # 6. 保存模型
            self.save_models()

            # 7. 预测
            final_pred = self.predict(X_test_fe)

            # 8. 保存预测结果
            submit = self.save_predictions(final_pred)

            print("\n" + "="*80)
            print("Pipeline Completed Successfully!")
            print("="*80)
            print(f"\nExpected Performance:")
            print(f"  Validation MAE: {best_mae:.2f}")
            print(f"  Expected Test MAE: ~{best_mae + 10:.0f}-{best_mae + 40:.0f}")
            print(f"\nFinal predictions: ../prediction_result/predictions.csv")

            return submit

        except Exception as e:
            print(f"\n[ERROR] Pipeline failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def load_data_for_test(self):
        """仅加载测试数据（用于已有模型的快速预测）"""
        test_path = '../data/used_car_testA_20200313.csv'
        print(f"\nReading test data from: {test_path}")
        test_data = pd.read_csv(test_path, sep=' ')
        print(f"Test data shape: {test_data.shape}")
        return test_data


def main():
    """主函数"""
    import sys

    print("="*80)
    print("Used Car Price Prediction - Advanced Version")
    print("Competition Submission Code")
    print("="*80)

    # 检查命令行参数
    force_retrain = '--retrain' in sys.argv or '-r' in sys.argv

    # 创建预测器
    predictor = AdvancedUsedCarPricePredictor()

    # 检查是否已有训练好的模型
    existing_models, missing_models = predictor.check_models_exist()

    if existing_models and not missing_models and not force_retrain:
        print(f"\n{'='*80}")
        print(f"Found {len(existing_models)} trained models!")
        print(f"Loading existing models and skipping training (30-60 min saved)")
        print(f"Use --retrain or -r flag to force retraining")
        print(f"{'='*80}")

        # 快速模式：直接加载模型并预测
        try:
            # 加载模型
            model_names, weights = predictor.load_trained_models()

            # 加载测试数据
            print("\nLoading test data...")
            test_path = '../data/used_car_testB_20200421.csv'
            test_data = pd.read_csv(test_path, sep=' ')
            print(f"Test data shape: {test_data.shape}")

            X_test = test_data.copy()
            predictor.test_ids = X_test['SaleID'].values
            X_test = X_test.drop(['SaleID'], axis=1, errors='ignore')

            # 特征工程
            print("\nApplying feature engineering...")
            train_path = '../data/used_car_train_20200313.csv'
            train_data = pd.read_csv(train_path, sep=' ')
            y_train = train_data['price']
            X_train = train_data.drop('price', axis=1)

            # 使用训练数据来计算统计特征
            _, X_test_fe = predictor.fe.process_features(train_data, test_data)
            X_test_fe = X_test_fe.drop(['SaleID', 'price'], axis=1, errors='ignore')

            # 处理分类特征
            categorical_cols = ['brand', 'model', 'bodyType', 'fuelType', 'gearbox',
                               'notRepairedDamage', 'age_segment']
            categorical_cols = [col for col in categorical_cols if col in X_test_fe.columns]

            for col in categorical_cols:
                if X_test_fe[col].dtype.name == 'category':
                    X_test_fe[col] = X_test_fe[col].astype(str).replace('nan', 'unknown')
                elif X_test_fe[col].dtype == 'object':
                    X_test_fe[col] = X_test_fe[col].fillna('unknown')

            # 确保数值列无缺失
            numeric_cols = X_test_fe.select_dtypes(include=[np.number]).columns.tolist()
            for col in numeric_cols:
                median_val = X_test_fe[col].median()
                if pd.isna(median_val):
                    median_val = 0
                X_test_fe[col] = X_test_fe[col].fillna(median_val)

            # 设置权重到trainer
            predictor.trainer.weights = weights

            # 预测
            final_pred = predictor.predict(X_test_fe)

            # 保存预测结果
            submit = predictor.save_predictions(final_pred)

            print("\n" + "="*80)
            print("Quick Prediction Completed Successfully!")
            print("="*80)
            print("\nPrediction result preview:")
            print(submit.head(10))
            print("\nPlease submit the predictions.csv file to the competition platform.")

            return

        except Exception as e:
            print(f"\n[ERROR] Quick prediction failed: {str(e)}")
            print("Falling back to full training pipeline...")
            import traceback
            traceback.print_exc()

    # 完整训练流程
    submit = predictor.run()

    if submit is not None:
        print("\n" + "="*80)
        print("SUCCESS!")
        print("="*80)
        print("\nPrediction result preview:")
        print(submit.head(10))
        print("\nPlease submit the predictions.csv file to the competition platform.")
    else:
        print("\n" + "="*80)
        print("FAILED!")
        print("="*80)
        print("\nPlease check the error messages above.")


if __name__ == "__main__":
    main()
