# %%
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# %%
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
df_comments = df_reviews.loc[:, ["review_score", "review_comment_message"]]
df_comments = df_comments.dropna(subset=["review_comment_message"])
df_comments = df_comments.reset_index(drop=True)
df_comments.columns = ["score", "comment"]


# %%
def find_patterns(re_pattern, text_list):
    p = re.compile(re_pattern)
    positions_dict = {}
    i = 0
    for c in text_list:
        match_list = []
        iterator = p.finditer(c)
        for match in iterator:
            match_list.append(match.span())
        control_key = f"Text idx {i}"
        if len(match_list) == 0:
            pass
        else:
            positions_dict[control_key] = match_list
        i += 1

    return positions_dict


def print_step_result(text_list_before, text_list_after, idx_list):
    i = 1
    for idx in idx_list:
        print(f"--- Text {i} ---\n")
        print(f"Before: \n{text_list_before[idx]}\n")
        print(f"After: \n{text_list_after[idx]}\n")
        i += 1


# %%
def re_breakline(text_list):
    return [re.sub("[\n\r]", " ", r) for r in text_list]


# %%
reviews = list(df_comments["comment"].values)
reviews_breakline = re_breakline(reviews)
df_comments["re_breakline"] = reviews_breakline
print_step_result(reviews, reviews_breakline, idx_list=[98])


# %%
def re_hyperlinks(text_list):
    pattern = (
        "https?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+"
    )
    return [re.sub(pattern, " link ", r) for r in text_list]


# %%
reviews_hyperlinks = re_hyperlinks(reviews_breakline)
df_comments["re_hyperlinks"] = reviews_hyperlinks

print_step_result(reviews, reviews_hyperlinks, idx_list=[10607])


# %%
def re_dates(text_list):
    pattern = r"([0-2][0-9]|(3)[0-1])(\/|\.)(((0)[0-9])|((1)[0-2]))(\/|\.)\d{2,4}"
    return [re.sub(pattern, " date ", r) for r in text_list]


# %%
reviews_dates = re_dates(reviews_hyperlinks)
df_comments["re_dates"] = reviews_dates
print_step_result(reviews_hyperlinks, reviews_dates, idx_list=[567])
