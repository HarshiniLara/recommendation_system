# import psutil
# from time import time
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import tensorflow_recommenders as tfrs
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.losses import MeanSquaredError
from constants1 import (
    USER_CATEGORICAL_COLUMNS, USER_NUMERICAL_COLUMNS, 
    ITEM_CATEGORICAL_COLUMNS, ITEM_NUMERICAL_COLUMNS, 
    ITEM_CATEGORICAL_ENGINEERED_FEATURES, ITEM_NUMERICAL_ENGINEERED_FEATURES,
    LEAD_COUNT_THRESHOLD, TOP_K, DAYS_LIMIT
)

class Preprocessor:
    def __init__(self, categorical_columns, numerical_columns):
        self.categorical_columns = categorical_columns
        self.numerical_columns = numerical_columns
        self.ohe = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
        self.scaler = MinMaxScaler()

    def fit_transform(self, train_data):
        categorical_data = train_data[self.categorical_columns]
        categorical_ohe = self.ohe.fit_transform(categorical_data)
        numerical_data = train_data[self.numerical_columns]
        numerical_scaled = self.scaler.fit_transform(numerical_data)
        combined_features = np.hstack([numerical_scaled, categorical_ohe])
        return combined_features

    def transform(self, test_data):
        categorical_data = test_data[self.categorical_columns]
        categorical_ohe = self.ohe.transform(categorical_data)
        numerical_data = test_data[self.numerical_columns]
        numerical_scaled = self.scaler.transform(numerical_data)
        combined_features = np.hstack([numerical_scaled, categorical_ohe])
        return combined_features

class TwoTowerRecommendationModel(tfrs.models.Model):
    def __init__(self, user_input, item_input, embedding_size=223, dropout_rate=0.4):
        super().__init__()
        self.user_input = user_input 
        self.item_input = item_input

        self.user_embedding = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(user_input.shape[1],)),
            tf.keras.layers.Dense(embedding_size, activation='relu'),
            tf.keras.layers.Dropout(dropout_rate),
        ])
        self.item_embedding = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(item_input.shape[1],)),
            tf.keras.layers.Dense(embedding_size, activation='relu'),
            tf.keras.layers.Dropout(dropout_rate),
        ])
        self.recommendation_layer = tf.keras.layers.Dot(axes=1)

    def call(self, inputs):
        users, items = inputs
        user_embedding = self.user_embedding(users)
        item_embedding = self.item_embedding(items)
        return tf.keras.layers.Dot(axes=1)([user_embedding, item_embedding])

    def compute_loss(self, inputs, training=False):
        users, items, interactions = inputs
        user_embeddings = self.user_embedding(users)
        item_embeddings = self.item_embedding(items)
        user_embeddings_normalized = tf.nn.l2_normalize(user_embeddings, axis=1)
        item_embeddings_normalized = tf.nn.l2_normalize(item_embeddings, axis=1)
        cosine_similarity = tf.keras.layers.Dot(axes=1)([user_embeddings_normalized, item_embeddings_normalized])
        mse_loss = MeanSquaredError()
        loss = mse_loss(interactions, cosine_similarity)
        return loss

    def train_model(self, train_dataset, learning_rate=0.001, epochs=30):
        self.compile(optimizer=RMSprop(learning_rate=learning_rate), loss=self.compute_loss)
        self.fit(train_dataset, epochs=epochs)
        return self
    
    @staticmethod
    def recommend_items_for_new_user(new_user, self, ohe_leads, scaler_leads, item_embeddings, item_details, user_count_dict, threshold = LEAD_COUNT_THRESHOLD, top_k = TOP_K):
        new_user_df = pd.DataFrame([new_user])
        new_user_categorical = ohe_leads.transform(new_user_df[USER_CATEGORICAL_COLUMNS])
        new_user_numerical = scaler_leads.transform(new_user_df[USER_NUMERICAL_COLUMNS])
        new_user_combined = np.hstack([new_user_numerical, new_user_categorical])
        new_user_combined_tensor = tf.convert_to_tensor(new_user_combined, dtype=tf.float32)
        new_user_embedding = self.user_embedding(new_user_combined_tensor)
        new_user_embedding_normalized = tf.nn.l2_normalize(new_user_embedding, axis=1)
        item_embeddings_normalized = tf.nn.l2_normalize(item_embeddings, axis=1)
        cosine_similarities = tf.linalg.matmul(new_user_embedding_normalized, item_embeddings_normalized, transpose_b=True)
        sorted_indices = tf.argsort(cosine_similarities, direction='DESCENDING').numpy().flatten()

        top_recommendations = []
        general_recommendations = []
        top_positions_filled = 0

        for idx in sorted_indices:
            item_id = item_details.iloc[idx]['SalesRepID']
            current_user_count = user_count_dict.get(item_id, 0)
            item_data = {
                'SalesRepID': item_id,
                'Department': item_details.iloc[idx]['Department'],
                'Cosine_Similarity_Score': cosine_similarities.numpy().flatten()[idx],
                'LeadCount': current_user_count
            }

            if top_positions_filled < top_k:
                if current_user_count <= threshold:
                    top_recommendations.append(item_data)
                    top_positions_filled += 1
                else:
                    continue
            else:
                general_recommendations.append(item_data)

            if len(top_recommendations) + len(general_recommendations) >= top_k:
                break

        final_recommendations = top_recommendations + general_recommendations[:top_k - len(top_recommendations)]
        return pd.DataFrame(final_recommendations)

def filter_latest_unique_days(df, timestamp_col='Timestamp', days_limit=DAYS_LIMIT):
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    df_sorted = df.sort_values(by=timestamp_col, ascending=False)

    unique_days = set()
    filtered_rows = []

    for _, row in df_sorted.iterrows():
        current_day = row[timestamp_col].date()
        if current_day not in unique_days:
            unique_days.add(current_day)
        filtered_rows.append(row)
        if len(unique_days) == days_limit:
            break
    df_filtered = pd.DataFrame(filtered_rows)
    return df_filtered[['AccountID', 'SalesRepID', timestamp_col]]

def get_item_user_counts(df, timestamp_col='Timestamp', days_limit=DAYS_LIMIT):
    df_filtered = filter_latest_unique_days(df, timestamp_col, days_limit)
    unique_activities = df_filtered[['AccountID', 'SalesRepID']].drop_duplicates()

    user_count_per_item = unique_activities.groupby('SalesRepID').size().reset_index(name='LeadCount')
    user_count_dict = user_count_per_item.set_index('SalesRepID')['LeadCount'].to_dict()

    return user_count_dict

def collect_user_feedback(recommended_items):
    feedback_dict = {}
    print("Provide feedback for the recommended items:")

    for idx, row in recommended_items.iterrows():
        print(f"\nSalesRepID: {row['SalesRepID']}, Department: {row['Department']}, LeadCount: {row['LeadCount']}")
        while True:  # Loop until valid input is received
            try:
                feedback = input(f"Enter feedback for SalesRepID {row['SalesRepID']} (leave blank to skip): ")
                if feedback.strip() != "":
                    feedback_dict[idx] = float(feedback)
                else:
                    feedback_dict[idx] = None
                break  # Exit the loop if valid input is received
            except ValueError:
                print("Invalid input. Please provide a numeric value.")
    return feedback_dict

def automate_feedback_and_update_gradients(new_user, recommended_items, model, ohe_users, scaler_users, item_data, ohe_items, scaler_items):
    user_feedback = collect_user_feedback(recommended_items)
    new_user_df = pd.DataFrame([new_user])
    new_user_categorical = ohe_users.transform(new_user_df[USER_CATEGORICAL_COLUMNS])
    new_user_numerical = scaler_users.transform(new_user_df[USER_NUMERICAL_COLUMNS])
    new_user_combined = np.hstack([new_user_numerical, new_user_categorical])
    new_user_combined_tensor = tf.convert_to_tensor(new_user_combined, dtype=tf.float32)

    for item_idx, feedback in user_feedback.items():
        if feedback is not None:
            item_id = recommended_items.iloc[item_idx]['SalesRepID']
            item_row = item_data[item_data['SalesRepID'] == item_id]

            item_categorical = ohe_items.transform(item_row[ITEM_CATEGORICAL_COLUMNS+ITEM_CATEGORICAL_ENGINEERED_FEATURES])
            item_numerical = scaler_items.transform(item_row[ITEM_NUMERICAL_COLUMNS+ITEM_NUMERICAL_ENGINEERED_FEATURES])

            item_combined = np.hstack([item_numerical, item_categorical])
            item_combined_tensor = tf.convert_to_tensor(item_combined, dtype=tf.float32)

            with tf.GradientTape() as tape:
                cosine_similarity = model((new_user_combined_tensor, item_combined_tensor))

                mse_loss = tf.keras.losses.MeanSquaredError()
                loss = mse_loss(tf.convert_to_tensor([[feedback]], dtype=tf.float32), cosine_similarity)

            gradients = tape.gradient(loss, model.trainable_variables)
            model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))

            print(f"Updated model for SalesRepID {item_id} with feedback: {feedback}")

# def track_memory():
#     process = psutil.Process()
#     mem_info = process.memory_info()
#     return mem_info.rss / (1024 ** 2) 

if __name__ == '__main__':
    # start_train_time = time()
    # start_train_memory = track_memory()

    account_data = pd.read_csv('Account_data.csv')
    sales_rep_data = pd.read_csv('Sales_rep_data.csv')
    activity_logs = pd.read_csv('Activity_logs.csv')
    original_data = activity_logs

    activity_logs = activity_logs[['DealID', 'AccountID', 'Stage', 'StageProbability', 'SalesRepID']]
    account_data = account_data.drop(columns=['Company', 'Industry'])
    sales_rep_data = sales_rep_data.drop(columns=['Name', 'Gender'])

    activity_logs['StageProbability'] = pd.to_numeric(activity_logs['StageProbability'], errors='coerce')
    final_stage = activity_logs[activity_logs['StageProbability'].isna()]

    feedback_map = {}
    for deal_id in final_stage['DealID'].unique():
        last_stage = final_stage[final_stage['DealID'] == deal_id]
        if not last_stage.empty:
            final_stage_info = last_stage.iloc[-1]
            if final_stage_info['Stage'] == 'Closed Won':
                feedback_map[deal_id] = 1
            elif final_stage_info['Stage'] == 'Closed Lost':
                feedback_map[deal_id] = 0

    def assign_feedback(row):
        deal_id = row['DealID']
        if pd.isna(row['StageProbability']):
            return feedback_map.get(deal_id, np.nan)
        else:
            return np.nan

    activity_logs['feedback'] = activity_logs.apply(assign_feedback, axis=1)
    activity_logs['feedback'] = activity_logs.groupby('DealID')['feedback'].transform('first')
    activity_logs = activity_logs.drop(columns=['StageProbability'])
    activity_logs = activity_logs[~activity_logs['Stage'].isin(['Closed Won', 'Closed Lost'])]
    lead_data = pd.merge(activity_logs, account_data, on='AccountID', how='inner')

    positive_samples = lead_data[lead_data['feedback'] == 1]
    sales_rep_averages = positive_samples.groupby('SalesRepID').agg(
        avg_headcount=('Headcount', 'mean'),
        avg_revenue=('AnnualRevenue', 'mean')
    ).reset_index()

    sales_rep_averages['avg_headcount_bin'] = pd.cut(sales_rep_averages['avg_headcount'],
                                                     bins=[0, 200, 600, 1000],
                                                     labels=['Small', 'Medium', 'Large'])

    sales_rep_averages['avg_revenue_bin'] = pd.cut(sales_rep_averages['avg_revenue'],
                                                   bins=[1000000, 15000000, 30000000, 50000000],
                                                   labels=['Low', 'Med', 'High'])

    sales_rep_data = sales_rep_data.drop(columns=['avg_headcount_bin', 'avg_revenue_bin'], errors='ignore')

    stage_frequency = positive_samples.groupby(['SalesRepID', 'DealID']).size().reset_index(name='stage_count')
    avg_stage_frequency = stage_frequency.groupby('SalesRepID')['stage_count'].mean().reset_index(name='avg_stage_frequency')

    deal_stage_count = positive_samples.groupby('DealID').size().reset_index(name='total_stage_count')
    sales_rep_deals = pd.merge(stage_frequency[['SalesRepID', 'DealID']], deal_stage_count, on='DealID', how='inner')
    avg_total_stages = sales_rep_deals.groupby('SalesRepID')['total_stage_count'].mean().reset_index(name='avg_total_stages')

    avg_stage_frequency = pd.merge(avg_stage_frequency, avg_total_stages, on='SalesRepID', how='inner')
    avg_stage_frequency['stage_frequency_ratio'] = avg_stage_frequency['avg_stage_frequency'] / avg_stage_frequency['avg_total_stages']

    sales_rep_data = pd.merge(sales_rep_data, avg_stage_frequency[['SalesRepID', 'avg_stage_frequency', 'stage_frequency_ratio']],
                              on='SalesRepID', how='inner')

    sales_rep_data = pd.merge(sales_rep_data, sales_rep_averages[['SalesRepID', 'avg_headcount_bin', 'avg_revenue_bin']],
                              on='SalesRepID', how='inner')
    sales_rep_data.to_csv("sales_rep.csv", index=False)

    activity_logs = activity_logs.merge(sales_rep_data, on='SalesRepID', how='inner').drop_duplicates()
    activity_logs = activity_logs.merge(account_data, on='AccountID', how='inner')

    activity_logs['interaction'] = activity_logs.groupby(['AccountID', 'Stage', 'SalesRepID'])['feedback'].transform('mean')
    activity_logs = activity_logs.drop(columns=['DealID', 'AccountID', 'feedback']).drop_duplicates()

    user_categorical_columns = USER_CATEGORICAL_COLUMNS
    user_numerical_columns = USER_NUMERICAL_COLUMNS
    item_categorical_columns = ITEM_CATEGORICAL_COLUMNS+ITEM_CATEGORICAL_ENGINEERED_FEATURES
    item_numerical_columns = ITEM_NUMERICAL_COLUMNS+ITEM_NUMERICAL_ENGINEERED_FEATURES

    interaction_data = activity_logs[user_categorical_columns + user_numerical_columns + item_categorical_columns + item_numerical_columns + ['interaction']]
    
    train_data, test_data = train_test_split(interaction_data, test_size=0.2, random_state=42)
    
    user_preprocessor = Preprocessor(categorical_columns=user_categorical_columns, numerical_columns=user_numerical_columns)
    item_preprocessor = Preprocessor(categorical_columns=item_categorical_columns, numerical_columns=item_numerical_columns)

    train_user_features = user_preprocessor.fit_transform(train_data[user_categorical_columns + user_numerical_columns])
    train_item_features = item_preprocessor.fit_transform(train_data[item_categorical_columns + item_numerical_columns])

    test_user_features = user_preprocessor.transform(test_data[user_categorical_columns + user_numerical_columns])
    test_item_features = item_preprocessor.transform(test_data[item_categorical_columns + item_numerical_columns])

    train_dataset = tf.data.Dataset.from_tensor_slices((train_user_features, train_item_features, train_data['interaction']))
    train_dataset = train_dataset.batch(32)

    test_dataset = tf.data.Dataset.from_tensor_slices((test_user_features, test_item_features, test_data['interaction']))
    test_dataset = test_dataset.batch(32)

    model = TwoTowerRecommendationModel(
        user_input=train_user_features,
        item_input=train_item_features,
    )

    trained_model = model.train_model(train_dataset, learning_rate=0.0008, epochs=27)

    model.save("model.h5")

    # end_train_time = time()
    # end_train_memory = track_memory()

    # elapsed_train_time = end_train_time - start_train_time
    # peak_training_memory = max(start_train_memory, end_train_memory)

    # print(f"Training time: {elapsed_train_time} seconds")
    # print(f"Peak memory user during training: {peak_training_memory:.2f} MB")

    # start_pred_time = time()
    # start_pred_memory = track_memory()

    item_data = sales_rep_data
    sales_rep_features = item_data[item_categorical_columns + item_numerical_columns]
    item_data_categorical = sales_rep_features[item_categorical_columns]
    item_data_numerical = sales_rep_features[item_numerical_columns]

    item_data_categorical_ohe = item_preprocessor.ohe.transform(item_data_categorical)
    item_data_numerical_scaled = item_preprocessor.scaler.transform(item_data_numerical)
    item_data_preprocessed = np.hstack([item_data_numerical_scaled, item_data_categorical_ohe])
    item_data_tensor = tf.convert_to_tensor(item_data_preprocessed, dtype=tf.float32)
    item_embeddings = trained_model.item_embedding(item_data_tensor)

    user_count_dict = get_item_user_counts(original_data, days_limit=DAYS_LIMIT)

    new_user = {
        'Source': 'Web Form',
        'Stage': 'Qualification',
        'Headcount': 170,
        'AnnualRevenue': 10700000
    }

    top_3_items = model.recommend_items_for_new_user (
    new_user, 
    model, 
    user_preprocessor.ohe, 
    user_preprocessor.scaler, 
    item_embeddings,
    item_data,  
    user_count_dict,  
    threshold=LEAD_COUNT_THRESHOLD,  
    top_k=TOP_K
    )
    print(top_3_items)

    # end_pred_time = time()
    # end_pred_memory = track_memory()
    # peak_prediction_memory = max(start_pred_memory, end_pred_memory)

    automate_feedback_and_update_gradients(
        new_user,               
        top_3_items,       
        model,                  
        user_preprocessor.ohe, 
        user_preprocessor.scaler, 
        item_data,          
        item_preprocessor.ohe,
        item_preprocessor.scaler
    )

    # print(f"Prediction time: {end_pred_time - start_pred_time} seconds")
    # print(f"Peak memory user during prediction: {peak_prediction_memory:.2f} MB")