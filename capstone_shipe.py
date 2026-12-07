"""ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Trenton Shipe
Date: 12/6/2026
Business Questions:
  1. How does default risk vary by credit score?
  2. Which industries generate the most profit?
  3. Do higher interest rates compensate for losses?
AI disclosure: ChatGPT helped me understand and install pandas, matplotlib, and seaborn.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / 'data/capstone_finance.csv'
charts = ROOT / 'charts'
charts.mkdir(exist_ok=True)
df = pd.read_csv(DATA_FILE)
print('Raw shape:', df.shape)
print(df.head()); df.info(); print(df.isnull().sum()); print(df.describe())
# Inspection: 30 missing dates, 128 missing regions, 91 missing scores;
# currency columns are text, industry has inconsistent spelling/case,
# employees reaches 9999, and exact duplicate records exist.

# 2. CLEAN
# Remove exact duplicates before imputation to avoid counting loans twice.
df = df.drop_duplicates().copy()
df.columns = df.columns.str.lower().str.replace(' ', '_')
# Parse mixed date formats; remove unusable dates and IDs for traceability.
df['application_date'] = pd.to_datetime(df['application_date'], format='mixed', errors='coerce')
df = df.dropna(subset=['loan_id', 'application_date']).copy()
# Convert currency text to numbers; retain negative profit as real losses.
for col in ['loan_amount', 'profit']:
    df[col] = pd.to_numeric(df[col].str.replace('$', '', regex=False).str.replace(',', '', regex=False), errors='coerce')
# Nonpositive principal and placeholder employee counts are not valid loans.
df = df[(df['loan_amount'] > 0) & (df['employees'] != 9999)].copy()
df = df.dropna(subset=['profit'])
# Zero employees may represent a sole proprietor, so retain it.
# Keep unknown regions rather than inventing locations.
df['region'] = df['region'].fillna('Unknown')
# Median imputation retains records; flag imputed scores and exclude them
# from score-based comparisons to avoid distorting risk groups.
df['score_imputed'] = df['credit_score'].isna()
df['credit_score'] = df['credit_score'].fillna(df['credit_score'].median())
# Standardize industry labels and fix the two observed misspellings.
df['industry'] = df['industry'].str.strip().str.title().replace({'Resturants':'Restaurants','Constrction':'Construction'})
print('Clean shape:', df.shape)

# 3. DERIVED COLUMNS
df['defaulted'] = df['loan_status'].eq('Default')
df['score_band'] = pd.cut(df['credit_score'], [0, 619, 679, 739, 850], labels=['Below 620','620–679','680–739','740+'])
df['month'] = df['application_date'].dt.to_period('M').astype(str)
known = df[~df['score_imputed']].copy()
sns.set_theme(style='whitegrid')

# 4. DESCRIPTIVE SUMMARY
print(df.describe()); print(df.groupby('region')['profit'].sum())
print('Known scores:', len(known), 'Industries:', df['industry'].nunique())

def save(name):
    plt.tight_layout()
    plt.savefig(charts / name, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

# 5. BUSINESS QUESTION 1
# How does default rate vary by credit score?
risk = known.groupby('score_band', observed=True)['defaulted'].agg(['mean','size'])
risk['rate'] = risk['mean'] * 100
print(risk)
plt.figure(figsize=(7,3.2)); risk['rate'].plot.bar(rot=0, color='#32658c')
plt.title('Default rate by credit score'); plt.xlabel('Credit score band'); plt.ylabel('Default rate (%)')
save('default_rate.png')
# Finding: Lower credit score groups have higher observed default rates. Among 4,817 loans with observed scores, 26.75% of loans below 620 were in default, compared with 3.39% for scores of 740 or higher (501 and 884 loans, respectively). This is a 23.35 percentage-point difference using unrounded rates. 

# 6. BUSINESS QUESTION 2
# Which industries generate the most and least total profit?
industry = df.groupby('industry')['profit'].sum().sort_values()
print(industry)
plt.figure(figsize=(7,3.2)); (industry/1e6).plot.barh(color=['#b94d45' if v<0 else '#32658c' for v in industry])
plt.title('Net profit by industry'); plt.xlabel('Profit ($ millions)'); plt.ylabel('Industry')
save('industry_profit.png')
# Finding: Industry totals reveal where realized losses are concentrated. Technology led with $1.92 million in net profit. Restaurants had the largest loss with $4.56 million. These are total dollar amounts, not risk-adjusted returns.

# 7. BUSINESS QUESTION 3
# Do higher rates offset realized losses in lower-score groups?
returns = known.groupby('score_band', observed=True).agg(rate=('interest_rate','mean'), profit=('profit','sum'), principal=('loan_amount','sum'))
returns['profit_pct'] = 100 * returns['profit'] / returns['principal']
print(returns)
plt.figure(figsize=(7,3.2)); returns[['rate','profit_pct']].rename(columns={'rate':'Mean annual interest rate','profit_pct':'Profit / principal to date'}).plot.bar(ax=plt.gca(), rot=0, color=['#32658c','#d18b46'])
plt.title('Interest rates and realized profitability'); plt.xlabel('Credit score band'); plt.ylabel('Percent (%)'); plt.legend(fontsize=8)
save('risk_vs_return.png')
# Finding: contractual rates and realized profit are different measures;
# higher rates do not necessarily offset observed credit losses. Loans below 620 carried an average annual interest rate of 13.77%, but net profit to date was -6.75% of original principal. Loans with scores of 740+ averaged a 7.33% rate and earned 2.16% of principal. Higher contractual rates did not offset observed losses in the lowest-score group. 


# 8. SAVE CLEAN DATA
df.to_csv(ROOT / 'data/clean_data.csv', index=False)
print('Capstone complete. Clean data saved to data/clean_data.csv')