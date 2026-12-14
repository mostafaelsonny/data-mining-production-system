"""
src/association/model.py
========================
Frequent Itemset Mining (Apriori vs FP-Growth) & Rule Generation
Owner: Marwa
"""

import time
import pandas as pd
try:
    from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
except ImportError:
    apriori = fpgrowth = association_rules = None

def mine_association_rules(basket: pd.DataFrame, min_support: float = 0.05, min_confidence: float = 0.2):
    """
    Mines frequent patterns and generates association rules.
    """
    if fpgrowth is None:
        raise ImportError("mlxtend is required for rule mining.")
        
    start_time = time.time()
    frequent_itemsets = fpgrowth(basket, min_support=min_support, use_colnames=True)
    mining_time = time.time() - start_time
    
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    rules['antecedents_str'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
    rules['consequents_str'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
    rules = rules.sort_values(by='lift', ascending=False)
    
    return rules, mining_time
def compare_algorithms(basket: pd.DataFrame, min_support: float = 0.02) -> pd.DataFrame:
    """
    Runs Apriori and FP-Growth on the same basket and compares their speed.
    Returns a small table with the time and itemset count of each.
    """
    if apriori is None or fpgrowth is None:
        raise ImportError("mlxtend is required for rule mining.")

    start_time = time.time()
    itemsets_apriori = apriori(basket, min_support=min_support, use_colnames=True)
    apriori_time = time.time() - start_time

    start_time = time.time()
    itemsets_fpgrowth = fpgrowth(basket, min_support=min_support, use_colnames=True)
    fpgrowth_time = time.time() - start_time

    comparison = pd.DataFrame({
        'algorithm': ['Apriori', 'FP-Growth'],
        'time_seconds': [round(apriori_time, 2), round(fpgrowth_time, 2)],
        'itemsets_found': [len(itemsets_apriori), len(itemsets_fpgrowth)],
    })
    return comparison

if __name__ == "__main__":
    import os
    df = pd.read_pickle('datasets/association/basket_matrix.pkl')

    rules, t = mine_association_rules(df, min_support=0.02)
    os.makedirs('models/association', exist_ok=True)
    rules.to_csv('models/association/association_rules.csv', index=False)
    print('rules saved:', len(rules))

    comparison = compare_algorithms(df, min_support=0.02)
    os.makedirs('results/association', exist_ok=True)
    comparison.to_csv('results/association/algorithm_comparison.csv', index=False)
    print(comparison)    
