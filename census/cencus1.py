import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import glob

def load_and_clean(file_path, year):
    df = pd.read_csv(file_path)
    # 删除 _id
    if "_id" in df.columns:
        df = df.drop(columns=["_id"])
    # 转成长表格
    df_long = df.melt(
        id_vars=["Category", "Topic", "Attribute"],
        var_name="Neighbourhood",
        value_name="Value"
    )
    df_long = df_long.dropna(subset=["Value"]).reset_index(drop=True)
    # 只取人口总数
    df_pop = df_long[
        (df_long["Topic"] == "Population") &
        (df_long["Attribute"] == f"Population, {year} - 100% Data") &
        (df_long["Neighbourhood"] != "City of Toronto")
    ][["Neighbourhood", "Value"]]
    df_pop["Year"] = year
    return df_pop

def load_and_clean_2016(file_path, year):
    df = pd.read_csv(file_path)
    # 删除 _id
    if "_id" in df.columns:
        df = df.drop(columns=["_id"])
    # 转成长表格
    df_long = df.melt(
        id_vars=["Category", "Topic", "Characteristic"],
        var_name="Neighbourhood",
        value_name="Value"
    )
    df_long = df_long.dropna(subset=["Value"]).reset_index(drop=True)
    # 只取人口总数
    df_pop = df_long[
        (df_long["Topic"] == "Population") &
        (df_long["Characteristic"] == f"Population, {year} - 100% Data") &
        (df_long["Neighbourhood"] != "City of Toronto")
    ][["Neighbourhood", "Value"]]
    df_pop["Year"] = year
    return df_pop

# 读取所有年份
files_years = {
    2001: "neighbourhood-profiles-2001-140-model.csv",
    2006: "neighbourhood-profiles-2006-140-model.csv",
    2011: "neighbourhood-profiles-2011-140-model.csv"
}

data_list = []
for year, file in files_years.items():
    data_list.append(load_and_clean(file, year))

data_list.append(load_and_clean_2016("neighbourhood-profiles-2016-140-model.csv", 2016))

df_all = pd.concat(data_list, ignore_index=True)

# 创建滞后特征
df_all = df_all.sort_values(["Neighbourhood", "Year"])
df_all["Pop_Lag1"] = df_all.groupby("Neighbourhood")["Value"].shift(1)
df_all["Pop_Lag2"] = df_all.groupby("Neighbourhood")["Value"].shift(2)
df_all["Growth_Lag1"] = (df_all["Value"] - df_all["Pop_Lag1"]) / df_all["Pop_Lag1"]

# 删除第一二年（没有滞后数据）
df_all = df_all.dropna().reset_index(drop=True)

# 设置目标
df_all["Target_Pop"] = df_all["Value"]

# 特征 & 目标
X = df_all[["Year", "Neighbourhood", "Pop_Lag1", "Pop_Lag2", "Growth_Lag1"]]
y = df_all["Target_Pop"]

# One-hot 编码社区
X = pd.get_dummies(X, columns=["Neighbourhood"], drop_first=True)

# 划分训练集（2006-2016）和测试集
print(f"Total data points: {len(X)}")
print(f"Data shape: {X.shape}")
print(f"Years in dataset: {sorted(df_all['Year'].unique())}")

# Remove shuffle=False to avoid ValueError
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 训练 Random Forest
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# 预测 & 评估
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print(f"模型 MAE: {mae:.2f}")

# 特征重要性
feat_imp = pd.Series(model.feature_importances_, index=X.columns)
feat_imp.sort_values(ascending=False).head(10).plot(kind="bar")
plt.title("Feature Importance")
plt.show()

# 预测 2021 年
future_2021 = df_all[df_all["Year"] == 2016].copy()
future_2021["Year"] = 2021
future_2021["Pop_Lag1"] = future_2021["Value"]
future_2021["Pop_Lag2"] = future_2021.groupby("Neighbourhood")["Pop_Lag1"].shift(1)
future_2021["Growth_Lag1"] = future_2021["Growth_Lag1"].fillna(future_2021["Growth_Lag1"].mean())

# 预测值
X_future = future_2021[["Year", "Neighbourhood", "Pop_Lag1", "Pop_Lag2", "Growth_Lag1"]]
X_future = pd.get_dummies(X_future, columns=["Neighbourhood"], drop_first=True)

# 对齐列（防止缺列）
X_future = X_future.reindex(columns=X.columns, fill_value=0)

future_2021["Predicted_2021"] = model.predict(X_future)

print(future_2021[["Neighbourhood", "Predicted_2021"]])