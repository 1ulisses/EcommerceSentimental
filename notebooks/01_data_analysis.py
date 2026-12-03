# %%
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

for dirname, _, filenames in os.walk("../data"):
    for filename in filenames:
        print(os.path.join(dirname, filename))

df_item = pd.read_csv("../data/olist_order_items_dataset.csv")
df_reviews = pd.read_csv("../data/olist_order_reviews_dataset.csv")
df_orders = pd.read_csv("../data/olist_orders_dataset.csv")
df_products = pd.read_csv("../data/olist_products_dataset.csv")
df_geolocation = pd.read_csv("../data/olist_geolocation_dataset.csv")
df_sellers = pd.read_csv("../data/olist_sellers_dataset.csv")
df_order_pay = pd.read_csv("../data/olist_order_payments_dataset.csv")
df_customers = pd.read_csv("../data/olist_customers_dataset.csv")
df_category = pd.read_csv("../data/product_category_name_translation.csv")

# %%
datasets = [
    df_customers,
    df_geolocation,
    df_orders,
    df_item,
    df_order_pay,
    df_reviews,
    df_products,
    df_sellers,
]
names = [
    "olist_customer",
    "olist_geolocation",
    "olist_orders",
    "olist_order_items",
    "olist_order_payments",
    "olist_order_reviews",
    "olist_products",
    "olist_sellers",
]

data_info = pd.DataFrame({})
data_info["dataset"] = names
data_info["n_rows"] = [df.shape[0] for df in datasets]
data_info["n_cols"] = [df.shape[1] for df in datasets]
data_info["null_amount"] = [df.isnull().sum().sum() for df in datasets]
data_info["qty_null_columns"] = [
    len([col for col, null in df.isnull().sum().items() if null > 0]) for df in datasets
]
data_info["null_columns"] = [
    ", ".join([col for col, null in df.isnull().sum().items() if null > 0])
    for df in datasets
]

data_info.style.background_gradient()
