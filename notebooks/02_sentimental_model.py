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


def find_changed_idx(text_list_before, text_list_after):
    return [
        i for i, (a, b) in enumerate(zip(text_list_before, text_list_after)) if a != b
    ]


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
# E.g.
reviews = list(df_comments["comment"].values)
reviews_breakline = re_breakline(reviews)
df_comments["re_breakline"] = reviews_breakline

breakline_idx = find_changed_idx(reviews, reviews_breakline)
print(f"re_breakline matched {len(breakline_idx)} reviews, e.g. {breakline_idx[:10]}")

print_step_result(reviews, reviews_breakline, idx_list=[9])


# %%
def re_hyperlinks(text_list):
    pattern = (
        r"https?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+"
    )
    return [re.sub(pattern, " link ", r) for r in text_list]


# %%
# E.g.
reviews_hyperlinks = re_hyperlinks(reviews_breakline)
df_comments["re_hyperlinks"] = reviews_hyperlinks

hyperlink_idx = find_changed_idx(reviews_breakline, reviews_hyperlinks)
print(f"matched {len(hyperlink_idx)} reviews, e.g. {hyperlink_idx[:10]}")

print_step_result(reviews_breakline, reviews_hyperlinks, idx_list=hyperlink_idx[:1])


# %%
def re_dates(text_list):
    pattern = r"([0-2][0-9]|(3)[0-1])(\/|\.)(((0)[0-9])|((1)[0-2]))(\/|\.)\d{2,4}"
    return [re.sub(pattern, " date ", r) for r in text_list]


# %%
# E.g.
reviews_dates = re_dates(reviews_hyperlinks)
df_comments["re_dates"] = reviews_dates

date_idx = find_changed_idx(reviews_hyperlinks, reviews_dates)
print(f"matched {len(date_idx)} reviews, e.g. {date_idx[:10]}")

print_step_result(reviews_hyperlinks, reviews_dates, idx_list=[1000])


# %%
def re_money(text_list):
    pattern = r"R\$\s*\d+(?:[.,]\s?\d+)*"
    return [re.sub(pattern, " money ", r) for r in text_list]


# %%
# E.g.
reviews_money = re_money(reviews_dates)
df_comments["re_money"] = reviews_money

money_idx = find_changed_idx(reviews_dates, reviews_money)
print(f"matched {len(money_idx)} reviews, e.g. {money_idx[:10]}")

print_step_result(reviews_dates, reviews_money, idx_list=money_idx[:2])


# %%
def re_numbers(text_list):
    return [re.sub("[0-9]+", " number ", r) for r in text_list]


# %%
# E.g.
reviews_numbers = re_numbers(reviews_money)
df_comments["re_numbers"] = reviews_numbers

num_idx = find_changed_idx(reviews_money, reviews_numbers)
print(f"matched {len(num_idx)} reviews, e.g. {num_idx[:10]}")

print_step_result(reviews_money, reviews_numbers, idx_list=[101])


# %%
def re_negation(text_list):
    return [re.sub("([nN][ãÃaA][oO][ñÑ]| [nN] )", " negation ", r) for r in text_list]


# %%
# E.g.
reviews_negation = re_negation(reviews_numbers)
df_comments["re_negation"] = reviews_negation

neg_idx = find_changed_idx(reviews_numbers, reviews_negation)
print(f"matched {len(neg_idx)} reviews, e.g. {neg_idx[:10]}")

print_step_result(reviews_numbers, reviews_negation, idx_list=neg_idx[:2])


# %%
def re_special_chars(text_list):
    return [re.sub("\W", " ", r) for r in text_list]


# %%
# E.g.
reviews_special = re_special_chars(reviews_negation)
df_comments["re_special_chars"] = reviews_special

special_idx = find_changed_idx(reviews_negation, reviews_special)
print(f"matched {len(special_idx)} reviews, e.g. {special_idx[:10]}")

print_step_result(reviews_negation, reviews_special, idx_list=special_idx[:3])


# %%
def re_whitespaces(text_list):
    whitespaces = [re.sub("\s+", " ", r) for r in text_list]
    whitespaces_start = [re.sub("[ \t]+$", "", r) for r in whitespaces]
    whitespaces_end = [re.sub("[ \t]+$", "", r) for r in whitespaces_start]
    return whitespaces_end


# %%
# E.g.
reviews_whitespaces = re_whitespaces(reviews_special)
df_comments["re_whitespaces"] = reviews_whitespaces

white_idx = find_changed_idx(reviews_special, reviews_whitespaces)
print(f"matched {len(white_idx)} reviews, e.g. {white_idx[:10]}")

print_step_result(reviews_special, reviews_whitespaces, idx_list=white_idx[:3])
