USER_CATEGORICAL_COLUMNS = ['Source', 'Stage']
USER_NUMERICAL_COLUMNS = ['Headcount', 'AnnualRevenue']

ITEM_CATEGORICAL_COLUMNS = ['Department', 'SalesRepID']
ITEM_NUMERICAL_COLUMNS = ['YearsOfExperience']
ITEM_CATEGORICAL_ENGINEERED_FEATURES = ['avg_headcount_bin', 'avg_revenue_bin']
ITEM_NUMERICAL_ENGINEERED_FEATURES = ['avg_stage_frequency', 'stage_frequency_ratio']

LEAD_COUNT_THRESHOLD = 3
TOP_K = 3
DAYS_LIMIT = 7
