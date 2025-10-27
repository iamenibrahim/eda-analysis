# main_eda.py
# Full Ames EDA + plots + ANOVA with robust column-name handling

import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

# Optional (post-hoc)
try:
    import statsmodels.api as sm
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    HAS_STATSMODELS = True
except Exception:
    HAS_STATSMODELS = False

# -----------------------------
# 0) Data loading (Google Drive)
# -----------------------------
ca_file_id = '1Gju7r9kliNPVmVE4-h9VRR9pefcxh4sC'
ca_url = f'https://drive.google.com/uc?id={ca_file_id}'

df = pd.read_csv(ca_url)

print("\n=== Raw Columns ===")
print(df.columns.tolist())

# ---------------------------------------------------
# 1) Column standardization (handles spaces/punctuation)
# ---------------------------------------------------
# Canonical set of columns we care about
canonical = [
    'SalePrice','GrLivArea','FullBath','BedroomAbvGr','TotRmsAbvGrd',
    'YearBuilt','OverallQual','Neighborhood','PoolArea','PoolQC',
    'MiscFeature','MiscVal','MoSold','YrSold','SaleType','SaleCondition'
]

# Explicit rename map for common spaced names in some CSV variants
rename_map = {
    'Sale Price': 'SalePrice',
    'Gr Liv Area': 'GrLivArea',
    'Full Bath': 'FullBath',
    'Bedroom AbvGr': 'BedroomAbvGr',
    'TotRms AbvGrd': 'TotRmsAbvGrd',
    'Year Built': 'YearBuilt',
    'Overall Qual': 'OverallQual',
    'Pool Area': 'PoolArea',
    'Pool QC': 'PoolQC',
    'Misc Feature': 'MiscFeature',
    'Misc Val': 'MiscVal',
    'Mo Sold': 'MoSold',
    'Yr Sold': 'YrSold',
    'Sale Type': 'SaleType',
    'Sale Condition': 'SaleCondition',
}

# Step 1: strip whitespace and apply explicit map
df.columns = df.columns.str.strip()
df.rename(columns=rename_map, inplace=True)

# Step 2: auto-normalize to catch other minor variants
def normalize(s: str) -> str:
    return re.sub(r'[^A-Za-z0-9]+', '', s).lower()

canon_lookup = {normalize(c): c for c in canonical}
auto_map = {}
for col in df.columns:
    key = normalize(col)
    if key in canon_lookup:
        auto_map[col] = canon_lookup[key]
df.rename(columns=auto_map, inplace=True)

print("\n=== Standardized Columns (after renaming) ===")
print(df.columns.tolist())

# ---------------------------------------
# 2) Quick EDA: head, info, nulls, stats
# ---------------------------------------
print("\n=== Dataset preview ===")
print(df.head())

print("\n=== Info ===")
df.info()

print("\n=== Missing values (count) ===")
print(df.isnull().sum())

print("\n=== Summary statistics (numeric) ===")
print(df.describe())

# ---------------------------------------
# 3) Feature subsets + safety checks
# ---------------------------------------
pool_sale_cols = [
    'PoolArea','PoolQC','Fence','MiscFeature','MiscVal',
    'MoSold','YrSold','SaleType','SaleCondition','SalePrice'
]
# Some datasets may not include 'Fence'—handle gracefully
pool_sale_cols = [c for c in pool_sale_cols if c in df.columns]
my_df = df[pool_sale_cols]

features = [
    'SalePrice','GrLivArea','FullBath','BedroomAbvGr',
    'TotRmsAbvGrd','YearBuilt','OverallQual','Neighborhood'
]
missing = [c for c in features if c not in df.columns]
if missing:
    raise KeyError(
        f"These expected columns are missing: {missing}\n"
        f"Available columns: {df.columns.tolist()}"
    )

df_subset = df[features].dropna()

# -----------------------
# 4) Plots / Visualizations
# -----------------------
sns.set_theme(context="notebook", style="whitegrid")

# 4.1 Histograms
plt.figure()
sns.histplot(df_subset['SalePrice'], kde=True)
plt.title('Distribution of Sale Prices')
plt.xlabel('SalePrice')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

plt.figure()
sns.histplot(df_subset['GrLivArea'], kde=True)
plt.title('Distribution of GrLivArea')
plt.xlabel('GrLivArea')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# 4.2 Correlation matrix (numeric features)
num_cols = ['SalePrice','GrLivArea','FullBath','BedroomAbvGr','TotRmsAbvGrd','YearBuilt','OverallQual']
corr = df[num_cols].dropna().corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, fmt=".2f", square=True)
plt.title('Correlation Matrix (Numeric Features)')
plt.tight_layout()
plt.show()

# 4.3 Clustered correlation heatmap
sns.clustermap(corr, annot=True, fmt=".2f", cmap="vlag")
plt.suptitle('Clustered Correlation Heatmap', y=1.02)
plt.show()

# 4.4 Pairplot (scatter matrix) for a manageable subset of neighborhoods
top_nbhds = df['Neighborhood'].value_counts().head(5).index
pp_df = df[df['Neighborhood'].isin(top_nbhds)][['SalePrice','GrLivArea','FullBath','BedroomAbvGr','OverallQual','Neighborhood']].dropna()
sns.pairplot(pp_df, vars=['SalePrice','GrLivArea','FullBath','BedroomAbvGr','OverallQual'], hue='Neighborhood', diag_kind='kde')
plt.suptitle('Pairplot of Core Features (Top 5 Neighborhoods)', y=1.02)
plt.show()

# 4.5 Boxplot & Violin: SalePrice by Neighborhood (Top N)
top_n = 8
top_neighs = df['Neighborhood'].value_counts().head(top_n).index
sub_nv = df[df['Neighborhood'].isin(top_neighs)][['Neighborhood','SalePrice']].dropna()

plt.figure(figsize=(12,6))
sns.boxplot(data=sub_nv, x='Neighborhood', y='SalePrice')
plt.title(f'SalePrice by Neighborhood (Top {top_n})')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

plt.figure(figsize=(12,6))
sns.violinplot(data=sub_nv, x='Neighborhood', y='SalePrice', inner='quartile', cut=0)
plt.title(f'SalePrice by Neighborhood (Violin, Top {top_n})')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 4.6 Hexbin: SalePrice vs GrLivArea
plt.figure(figsize=(7,5))
plt.hexbin(df['GrLivArea'], df['SalePrice'], gridsize=40, mincnt=1)
plt.xlabel('GrLivArea')
plt.ylabel('SalePrice')
plt.title('Hexbin: SalePrice vs GrLivArea')
plt.tight_layout()
plt.show()

# 4.7 2D KDE: SalePrice vs GrLivArea
plt.figure(figsize=(7,5))
sns.kdeplot(
    data=df[['GrLivArea','SalePrice']].dropna(),
    x='GrLivArea', y='SalePrice', fill=True, thresh=0.05, levels=50
)
plt.title('2D KDE: SalePrice vs GrLivArea')
plt.tight_layout()
plt.show()

# 4.8 Faceted histograms: SalePrice by OverallQual bands
qual_bins = pd.cut(df['OverallQual'], bins=[0,4,6,8,10],
                   labels=['Low (<=4)','Med (5-6)','High (7-8)','Top (9-10)'])
g = sns.FacetGrid(
    df.assign(QualBin=qual_bins).dropna(subset=['SalePrice','QualBin']),
    col='QualBin', col_wrap=2, height=3.2, sharex=False, sharey=False
)
g.map_dataframe(sns.histplot, x='SalePrice', kde=True)
g.set_titles(col_template='{col_name}')
g.fig.subplots_adjust(top=0.9)
g.fig.suptitle('SalePrice by Overall Quality Bands')
plt.show()

# ---------------------------------------
# 5) ANOVA: SalePrice ~ Neighborhood
# ---------------------------------------
groups = [
    df.loc[df['Neighborhood'] == nbhd, 'SalePrice'].dropna()
    for nbhd in df['Neighborhood'].dropna().unique()
]
# Filter out empty groups (just in case)
groups = [g for g in groups if len(g) > 0]

f_stat, p_val = stats.f_oneway(*groups)
print(f"\nANOVA results for SalePrice by Neighborhood:\nF-statistic = {f_stat:.2f}, p-value = {p_val:.5f}")

# ---------------------------------------
# 6) Optional post-hoc: Tukey HSD
# ---------------------------------------
if HAS_STATSMODELS:
    anv = df[['SalePrice','Neighborhood']].dropna()
    neigh_subset = anv['Neighborhood'].value_counts().head(6).index  # manageable
    anv = anv[anv['Neighborhood'].isin(neigh_subset)]
    tuk = pairwise_tukeyhsd(endog=anv['SalePrice'], groups=anv['Neighborhood'], alpha=0.05)
    print("\nTukey HSD (Top 6 Neighborhoods):")
    print(tuk.summary())
else:
    print("\n(statsmodels not installed) Skipping Tukey post-hoc.")
