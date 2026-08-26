def robust_ttest(data, group_col, value_col, group1_condition, group2_condition=None, alpha=0.05, logger=None):
    """
    Perform a robust two-group independent-samples t-test, automatically
    handling missing values and exceptional cases.

    Parameters:
    -----------
    data : pandas.DataFrame
        DataFrame containing the data.
    group_col : str
        Name of the grouping column.
    value_col : str
        Name of the numeric column, i.e., the variable to compare.
    group1_condition : function or str
        Filtering condition for group 1, such as a lambda function or string match.
    group2_condition : function or str, optional
        Filtering condition for group 2. If None, the complement of group 1 is used.
    alpha : float, default=0.05
        Significance level.

    Returns:
    --------
    dict : Dictionary containing the complete statistical results.
    """

    import pandas as pd
    import numpy as np
    from scipy import stats
    
    logger.info(f"=== 两组{value_col}比较的t检验 ===")

    # 1. Data cleaning
    clean_data = data.dropna(subset=[group_col, value_col]).copy()
    logger.info(f"原始数据量: {len(data)}")
    logger.info(f"清理后数据量: {len(clean_data)}")

    if len(clean_data) == 0:
        return {"error": "清理后无有效数据"}

    # 2. Grouping
    if isinstance(group1_condition, str):
        # String matching condition
        group1_mask = clean_data[group_col].str.contains(group1_condition, na=False)
    else:
        # Function condition
        group1_mask = group1_condition(clean_data[group_col])

    if group2_condition is None:
        group2_mask = ~group1_mask
    elif isinstance(group2_condition, str):
        group2_mask = clean_data[group_col].str.contains(group2_condition, na=False)
    else:
        group2_mask = group2_condition(clean_data[group_col])

    group1_data = clean_data[group1_mask][value_col]
    group2_data = clean_data[group2_mask][value_col]

    logger.info(f"组1样本量: {len(group1_data)}")
    logger.info(f"组2样本量: {len(group2_data)}")

    # 3. Validate data
    if len(group1_data) < 2 or len(group2_data) < 2:
        return {"error": f"样本量不足：组1={len(group1_data)}, 组2={len(group2_data)}"}

    if group1_data.std() == 0 and group2_data.std() == 0:
        return {"error": "两组标准差均为0，无变异性"}

    # 4. Run the t-test
    try:
        t_stat, p_value = stats.ttest_ind(group1_data, group2_data)

        if np.isnan(t_stat) or np.isnan(p_value):
            return {"error": "t检验返回NaN，数据可能存在问题"}

    except Exception as e:
        return {"error": f"t检验执行失败: {str(e)}"}

    # 5. Calculate descriptive statistics
    group1_mean = group1_data.mean()
    group1_std = group1_data.std()
    group2_mean = group2_data.mean()
    group2_std = group2_data.std()

    # 6. Calculate effect size (Cohen's d)
    pooled_std = np.sqrt(((len(group1_data) - 1) * group1_data.var() + 
                         (len(group2_data) - 1) * group2_data.var()) / 
                        (len(group1_data) + len(group2_data) - 2))

    cohens_d = (group1_mean - group2_mean) / pooled_std if pooled_std > 0 else 0

    # 7. Determine statistical significance
    if p_value < 0.001:
        significance = "***极显著 (p<0.001)"
    elif p_value < 0.01:
        significance = "**非常显著 (p<0.01)"
    elif p_value < alpha:
        significance = f"*显著 (p<{alpha})"
    else:
        significance = f"不显著 (p≥{alpha})"

    # 8. Interpret effect size
    if abs(cohens_d) < 0.2:
        effect_size = "小效应"
    elif abs(cohens_d) < 0.5:
        effect_size = "中等效应"
    elif abs(cohens_d) < 0.8:
        effect_size = "大效应"
    else:
        effect_size = "很大效应"

    # 9. Print results
    logger.info(f"\n{value_col}统计检验结果:")
    logger.info(f"组1均值: {group1_mean:.2f} ± {group1_std:.2f}")
    logger.info(f"组2均值: {group2_mean:.2f} ± {group2_std:.2f}")
    logger.info(f"均值差异: {group1_mean - group2_mean:.2f}")
    logger.info(f"t统计量: {t_stat:.4f}")
    logger.info(f"P值: {p_value:.6f}")
    logger.info(f"统计显著性: {significance}")
    logger.info(f"效应量 (Cohen's d): {cohens_d:.4f} ({effect_size})")

    # 10. Return complete results
    return {
        "t_statistic": t_stat,
        "p_value": p_value,
        "group1_mean": group1_mean,
        "group1_std": group1_std,
        "group1_n": len(group1_data),
        "group2_mean": group2_mean,
        "group2_std": group2_std,
        "group2_n": len(group2_data),
        "mean_difference": group1_mean - group2_mean,
        "cohens_d": cohens_d,
        "significance": significance,
        "effect_size": effect_size,
        "is_significant": p_value < alpha
    }
