# -*- coding: utf-8 -*-
"""
极致特征工程模块
集成高级特征工程技术，大幅提升模型性能
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class AdvancedFeatureEngineer:
    """极致特征工程类"""

    def __init__(self):
        self.label_encoders = {}
        self.target_encoders = {}
        self.stats = {}

    def process_date(self, date_str):
        """处理日期字符串"""
        try:
            date_str = str(date_str)
            if len(date_str) != 8:
                return pd.Series([np.nan, np.nan, np.nan, np.nan],
                               index=['year', 'month', 'day', 'date'])

            year = int(date_str[:4])
            month = int(date_str[4:6])
            day = int(date_str[6:8])

            if not (1 <= month <= 12 and 1 <= day <= 31):
                return pd.Series([np.nan, np.nan, np.nan, np.nan],
                               index=['year', 'month', 'day', 'date'])

            date = datetime(year, month, day)
            return pd.Series([year, month, day, date],
                            index=['year', 'month', 'day', 'date'])
        except (ValueError, TypeError):
            return pd.Series([np.nan, np.nan, np.nan, np.nan],
                           index=['year', 'month', 'day', 'date'])

    def create_time_features(self, data):
        """创建时间特征"""
        print("  [1/7] Creating time features...")

        # 处理日期
        reg_date_features = data['regDate'].apply(self.process_date)
        creat_date_features = data['creatDate'].apply(self.process_date)

        # 基础时间特征
        data['reg_year'] = reg_date_features['year']
        data['reg_month'] = reg_date_features['month']
        data['reg_day'] = reg_date_features['day']
        data['creat_year'] = creat_date_features['year']
        data['creat_month'] = creat_date_features['month']
        data['creat_day'] = creat_date_features['day']

        # 计算基准日期
        base_date = reg_date_features['date'].min()
        if pd.isna(base_date):
            base_date = datetime(2000, 1, 1)

        # 时间差
        data['reg_date_diff'] = (reg_date_features['date'] - base_date).dt.days
        data['creat_date_diff'] = (creat_date_features['date'] - base_date).dt.days

        # 填充缺失值
        data['reg_date_diff'].fillna(data['reg_date_diff'].median(), inplace=True)
        data['creat_date_diff'].fillna(data['creat_date_diff'].median(), inplace=True)
        for col in ['reg_year', 'reg_month', 'reg_day', 'creat_year', 'creat_month', 'creat_day']:
            data[col].fillna(data[col].median(), inplace=True)

        # 车辆年龄
        data['car_age'] = data['creat_year'] - data['reg_year']
        data['car_age_days'] = data['creat_date_diff'] - data['reg_date_diff']
        data['car_age_days'] = data['car_age_days'].clip(lower=0)

        # 车龄分段
        data['age_segment'] = pd.cut(data['car_age'],
                                    bins=[0, 1, 3, 5, 10, 100],
                                    labels=['0-1', '1-3', '3-5', '5-10', '10+'])

        # 每年行驶公里数
        data['km_per_year'] = data['kilometer'] / (data['car_age'] + 0.1)

        # 季节特征
        data['reg_season'] = data['reg_month'].apply(lambda x: (x % 12 + 3) // 3)

        # 是否新车
        data['is_new_car'] = (data['car_age'] < 1).astype(int)
        data['is_old_car'] = (data['car_age'] > 10).astype(int)

        # 车龄变换
        data['car_age_log'] = np.log1p(data['car_age'].clip(lower=0))
        data['car_age_sq'] = data['car_age'] ** 2
        data['car_age_sqrt'] = np.sqrt(data['car_age'].clip(lower=0))

        # 删除原始日期列
        data = data.drop(['regDate', 'creatDate'], axis=1, errors='ignore')

        return data

    def create_target_encoding(self, train_data, test_data, cat_cols, target_col='price'):
        """目标编码 - 最强的特征工程技巧"""
        print("  [2/7] Creating target encoding...")

        for col in cat_cols:
            if col not in train_data.columns:
                continue

            # K折目标编码
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            train_encoded = np.zeros(len(train_data))

            for train_idx, val_idx in kf.split(train_data):
                mean_target = train_data.iloc[train_idx].groupby(col)[target_col].mean()
                train_encoded[val_idx] = train_data.iloc[val_idx][col].map(mean_target)

            # 全局均值
            global_mean = train_data[target_col].mean()

            # 平滑处理
            count = train_data.groupby(col).size()
            smoothing = 1.0 / (1.0 + np.exp(-(count - 100) / 50))
            mean_target_smooth = smoothing * mean_target + (1 - smoothing) * global_mean

            train_data[f'{col}_te_mean'] = train_data[col].map(mean_target_smooth).fillna(global_mean)
            test_data[f'{col}_te_mean'] = test_data[col].map(mean_target_smooth).fillna(global_mean)

            # 标准差编码
            std_target = train_data.groupby(col)[target_col].std()
            train_data[f'{col}_te_std'] = train_data[col].map(std_target).fillna(0)
            test_data[f'{col}_te_std'] = test_data[col].map(std_target).fillna(0)

        return train_data, test_data

    def create_statistical_features(self, train_data, test_data):
        """创建统计特征"""
        print("  [3/7] Creating statistical features...")

        # 品牌级别统计
        if 'brand' in train_data.columns and 'price' in train_data.columns:
            for agg in ['mean', 'median', 'std', 'min', 'max']:
                brand_stat = train_data.groupby('brand')['price'].agg(agg)
                train_data[f'brand_price_{agg}'] = train_data['brand'].map(brand_stat)
                test_data[f'brand_price_{agg}'] = test_data['brand'].map(brand_stat)

                if agg == 'std':
                    train_data[f'brand_price_{agg}'] = train_data[f'brand_price_{agg}'].fillna(0)
                    test_data[f'brand_price_{agg}'] = test_data[f'brand_price_{agg}'].fillna(0)
                else:
                    train_data[f'brand_price_{agg}'] = train_data[f'brand_price_{agg}'].fillna(train_data['price'].median())
                    test_data[f'brand_price_{agg}'] = test_data[f'brand_price_{agg}'].fillna(train_data['price'].median())

        # 车型级别统计
        if 'model' in train_data.columns and 'price' in train_data.columns:
            for agg in ['mean', 'median', 'std']:
                model_stat = train_data.groupby('model')['price'].agg(agg)
                train_data[f'model_price_{agg}'] = train_data['model'].map(model_stat)
                test_data[f'model_price_{agg}'] = test_data['model'].map(model_stat)

                if agg == 'std':
                    train_data[f'model_price_{agg}'] = train_data[f'model_price_{agg}'].fillna(0)
                    test_data[f'model_price_{agg}'] = test_data[f'model_price_{agg}'].fillna(0)
                else:
                    train_data[f'model_price_{agg}'] = train_data[f'model_price_{agg}'].fillna(train_data['price'].median())
                    test_data[f'model_price_{agg}'] = test_data[f'model_price_{agg}'].fillna(train_data['price'].median())

        # 品牌×特征统计
        if 'brand' in train_data.columns:
            for col in ['power', 'kilometer']:
                if col in train_data.columns:
                    brand_stat = train_data.groupby('brand')[col].agg(['mean', 'std'])
                    train_data[f'brand_{col}_mean'] = train_data['brand'].map(brand_stat['mean'])
                    test_data[f'brand_{col}_mean'] = test_data['brand'].map(brand_stat['mean']).fillna(train_data[col].median())

                    train_data[f'brand_{col}_std'] = train_data['brand'].map(brand_stat['std']).fillna(0)
                    test_data[f'brand_{col}_std'] = test_data['brand'].map(brand_stat['std']).fillna(0)

        return train_data, test_data

    def create_interaction_features(self, data):
        """创建交互特征"""
        print("  [4/7] Creating interaction features...")

        # 缺失值处理
        numerical_features = ['power', 'kilometer'] + [f'v_{i}' for i in range(15)]

        for feature in numerical_features:
            if feature in data.columns:
                # 标记缺失值
                data[f'{feature}_missing'] = data[feature].isnull().astype(int)
                # 填充缺失值
                data[feature] = data[feature].fillna(data[feature].median())

        # 重要特征的两两交互
        important_features = ['v_0', 'v_3', 'v_12', 'power', 'kilometer']
        existing_features = [f for f in important_features if f in data.columns]

        for i, f1 in enumerate(existing_features):
            for f2 in existing_features[i+1:]:
                # 乘积
                data[f'{f1}_{f2}_mul'] = data[f1] * data[f2]
                # 比率
                data[f'{f1}_{f2}_div'] = data[f1] / (data[f2].abs() + 1)
                # 加和
                data[f'{f1}_{f2}_add'] = data[f1] + data[f2]

        # v_特征聚合
        v_cols = [f'v_{i}' for i in range(15) if f'v_{i}' in data.columns]
        if v_cols:
            data['v_sum'] = data[v_cols].sum(axis=1)
            data['v_mean'] = data[v_cols].mean(axis=1)
            data['v_std'] = data[v_cols].std(axis=1).fillna(0)
            data['v_max'] = data[v_cols].max(axis=1)
            data['v_min'] = data[v_cols].min(axis=1)
            data['v_range'] = data['v_max'] - data['v_min']

        return data

    def create_transform_features(self, data):
        """创建变换特征"""
        print("  [5/7] Creating transform features...")

        numeric_cols = ['power', 'kilometer', 'v_0', 'v_3', 'v_12']
        numeric_cols = [c for c in numeric_cols if c in data.columns]

        for col in numeric_cols:
            # 对数变换
            data[f'{col}_log'] = np.log1p(data[col].clip(lower=0))
            # 平方
            data[f'{col}_sq'] = data[col] ** 2
            # 立方
            data[f'{col}_cb'] = data[col] ** 3
            # 平方根
            data[f'{col}_sqrt'] = np.sqrt(data[col].clip(lower=0))
            # 倒数
            data[f'{col}_inv'] = 1 / (data[col].abs() + 1)

        return data

    def create_relative_features(self, data):
        """创建相对特征"""
        print("  [6/7] Creating relative features...")

        # 与brand均值的相对值
        if 'brand' in data.columns:
            for col in ['power', 'kilometer']:
                if f'brand_{col}_mean' in data.columns:
                    data[f'{col}_vs_brand'] = data[col] / (data[f'brand_{col}_mean'] + 1)
                    data[f'{col}_diff_brand'] = data[col] - data[f'brand_{col}_mean']

        # power与车龄的交互
        if 'power' in data.columns and 'car_age' in data.columns:
            data['power_per_age'] = data['power'] / (data['car_age'] + 1)
            data['power_age_mul'] = data['power'] * data['car_age']

        # 功率与排量比（如果v_0是排量相关）
        if 'power' in data.columns and 'v_0' in data.columns:
            data['power_v0_ratio'] = data['power'] / (data['v_0'].abs() + 1)
            data['power_v0_mul'] = data['power'] * data['v_0']

        return data

    def create_binning_features(self, data):
        """创建分箱特征"""
        print("  [7/7] Creating binning features...")

        # power分位数
        if 'power' in data.columns:
            try:
                data['power_qcut'] = pd.qcut(data['power'], q=10, labels=False, duplicates='drop')
            except:
                pass

        # kilometer分位数
        if 'kilometer' in data.columns:
            try:
                data['kilometer_qcut'] = pd.qcut(data['kilometer'], q=10, labels=False, duplicates='drop')
            except:
                pass

        # v_0分位数
        if 'v_0' in data.columns:
            try:
                data['v_0_qcut'] = pd.qcut(data['v_0'], q=10, labels=False, duplicates='drop')
            except:
                pass

        return data

    def process_features(self, train_data, test_data):
        """处理所有特征 - 主入口"""
        print("\n" + "="*60)
        print("Advanced Feature Engineering")
        print("="*60)

        # 1. 时间特征
        train_data = self.create_time_features(train_data)
        test_data = self.create_time_features(test_data)

        # 2. 目标编码（仅训练集有price）
        if 'price' in train_data.columns:
            cat_cols = ['brand', 'model', 'bodyType', 'fuelType', 'gearbox']
            cat_cols = [c for c in cat_cols if c in train_data.columns]
            train_data, test_data = self.create_target_encoding(
                train_data, test_data, cat_cols, 'price'
            )

        # 3. 统计特征
        if 'price' in train_data.columns:
            train_data, test_data = self.create_statistical_features(train_data, test_data)

        # 4. 交互特征
        train_data = self.create_interaction_features(train_data)
        test_data = self.create_interaction_features(test_data)

        # 5. 变换特征
        train_data = self.create_transform_features(train_data)
        test_data = self.create_transform_features(test_data)

        # 6. 相对特征
        train_data = self.create_relative_features(train_data)
        test_data = self.create_relative_features(test_data)

        # 7. 分箱特征
        train_data = self.create_binning_features(train_data)
        test_data = self.create_binning_features(test_data)

        print("\n✓ Advanced feature engineering completed!")
        print(f"  Training features: {train_data.shape[1]}")
        print(f"  Test features: {test_data.shape[1]}")

        return train_data, test_data


def main():
    """主函数 - 用于测试"""
    print("Advanced Feature Engineering Module")


if __name__ == "__main__":
    main()
