import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import tensorflow_recommenders as tfrs
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.losses import MeanSquaredError
from constants import (
    source, stage, headcount, annual_revenue, department, sales_rep_id, years_of_experience, 
    avg_headcount_bin, avg_revenue_bin, avg_stage_frequency, stage_frequency_ratio, 
    lead_count_threshold, top_k, days_limit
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

    def train_model(self, train_dataset, learning_rate=0.0008, epochs=27):
        self.compile(optimizer=RMSprop(learning_rate=learning_rate), loss=self.compute_loss)
        self.fit(train_dataset, epochs=epochs)
        return self
    
    def recommend_items_for_new_user(self, new_user, ohe_leads, scaler_leads, item_embeddings, item_details, user_count_dict):
        new_user_df = pd.DataFrame([new_user])
        new_user_categorical = ohe_leads.transform(new_user_df[[source, stage]])
        new_user_numerical = scaler_leads.transform(new_user_df[[headcount, annual_revenue]])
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
            item_id = item_details.iloc[idx][sales_rep_id]
            current_user_count = user_count_dict.get(item_id, 0)
            item_data = {
                sales_rep_id: item_id,
                department: item_details.iloc[idx][department],
                'Cosine_Similarity_Score': cosine_similarities.numpy().flatten()[idx],
                'LeadCount': current_user_count
            }

            if top_positions_filled < top_k:
                if current_user_count <= lead_count_threshold:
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

class Utility:
    def __init__(self):
        pass
    def filter_latest_unique_days(self, df, timestamp_col='Timestamp', days_limit=days_limit):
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
        return df_filtered[['AccountID', sales_rep_id, timestamp_col]]

    def get_item_user_counts(self, df, timestamp_col='Timestamp', days_limit=days_limit):
        df_filtered = self.filter_latest_unique_days(df, timestamp_col, days_limit)
        unique_activities = df_filtered[['AccountID', sales_rep_id]].drop_duplicates()

        user_count_per_item = unique_activities.groupby(sales_rep_id).size().reset_index(name='LeadCount')
        user_count_dict = user_count_per_item.set_index(sales_rep_id)['LeadCount'].to_dict()

        return user_count_dict

    def collect_user_feedback(self, recommended_items):
        feedback_dict = {}
        print("Provide feedback for the recommended items:")

        for idx, row in recommended_items.iterrows():
            print(f"\nsales_rep_id: {row[sales_rep_id]}, department: {row[department]}, LeadCount: {row['LeadCount']}")
            while True: 
                try:
                    feedback = input(f"Enter feedback for sales_rep_id {row[sales_rep_id]} (leave blank to skip): ")
                    if feedback.strip() != "":
                        feedback_dict[idx] = float(feedback)
                    else:
                        feedback_dict[idx] = None
                    break  
                except ValueError:
                    print("Invalid input. Please provide a numeric value.")
        return feedback_dict

    def automate_feedback_and_update_gradients(self, new_user, recommended_items, model, ohe_users, scaler_users, item_data, ohe_items, scaler_items, item_data_tensor):
        user_feedback = self.collect_user_feedback(recommended_items)
        new_user_df = pd.DataFrame([new_user])
        new_user_categorical = ohe_users.transform(new_user_df[[source, stage]])
        new_user_numerical = scaler_users.transform(new_user_df[[headcount, annual_revenue]])
        new_user_combined = np.hstack([new_user_numerical, new_user_categorical])
        new_user_combined_tensor = tf.convert_to_tensor(new_user_combined, dtype=tf.float32)

        for item_idx, feedback in user_feedback.items():
            if feedback is not None:
                item_id = recommended_items.iloc[item_idx][sales_rep_id]
                item_row = item_data[item_data[sales_rep_id] == item_id]

                item_categorical = ohe_items.transform(item_row[[department, sales_rep_id, avg_headcount_bin, avg_revenue_bin]])
                item_numerical = scaler_items.transform(item_row[[years_of_experience, avg_stage_frequency, stage_frequency_ratio]])

                item_combined = np.hstack([item_numerical, item_categorical])
                item_combined_tensor = tf.convert_to_tensor(item_combined, dtype=tf.float32)

                with tf.GradientTape() as tape:
                    cosine_similarity = model((new_user_combined_tensor, item_combined_tensor))

                    mse_loss = tf.keras.losses.MeanSquaredError()
                    loss = mse_loss(tf.convert_to_tensor([[feedback]], dtype=tf.float32), cosine_similarity)

                gradients = tape.gradient(loss, model.trainable_variables)
                model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))

                print(f"Updated model for sales_rep_id {item_id} with feedback: {feedback}")
        return model.item_embedding(item_data_tensor)
    
if __name__ == '__main__':
    account_data = pd.read_csv('Account_data.csv')
    sales_rep_data = pd.read_csv('Sales_rep_data.csv')
    activity_logs = pd.read_csv('Activity_logs.csv')
    original_data = activity_logs

    activity_logs = activity_logs[['DealID', 'AccountID', stage, 'StageProbability', sales_rep_id]]
    account_data = account_data.drop(columns=['Company', 'Industry'])
    sales_rep_data = sales_rep_data.drop(columns=['Name', 'Gender'])

    activity_logs['StageProbability'] = pd.to_numeric(activity_logs['StageProbability'], errors='coerce')
    final_stage = activity_logs[activity_logs['StageProbability'].isna()]

    feedback_map = {}
    for deal_id in final_stage['DealID'].unique():
        last_stage = final_stage[final_stage['DealID'] == deal_id]
        if not last_stage.empty:
            final_stage_info = last_stage.iloc[-1]
            if final_stage_info[stage] == 'Closed Won':
                feedback_map[deal_id] = 1
            elif final_stage_info[stage] == 'Closed Lost':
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
    activity_logs = activity_logs[~activity_logs[stage].isin(['Closed Won', 'Closed Lost'])]
    lead_data = pd.merge(activity_logs, account_data, on='AccountID', how='inner')

    positive_samples = lead_data[lead_data['feedback'] == 1]
    sales_rep_averages = positive_samples.groupby(sales_rep_id).agg(
        avg_headcount=(headcount, 'mean'),
        avg_revenue=(annual_revenue, 'mean')
    ).reset_index()

    sales_rep_averages[avg_headcount_bin] = pd.cut(sales_rep_averages['avg_headcount'],
                                                     bins=[0, 200, 600, 1000],
                                                     labels=['Small', 'Medium', 'Large'])

    sales_rep_averages[avg_revenue_bin] = pd.cut(sales_rep_averages['avg_revenue'],
                                                   bins=[1000000, 15000000, 30000000, 50000000],
                                                   labels=['Low', 'Med', 'High'])

    sales_rep_data = sales_rep_data.drop(columns=[avg_headcount_bin, avg_revenue_bin], errors='ignore')

    stage_freq = positive_samples.groupby([sales_rep_id, 'DealID']).size().reset_index(name='stage_count')
    avg_stage_freq_util = stage_freq.groupby(sales_rep_id)['stage_count'].mean().reset_index(name=avg_stage_frequency)

    deal_stage_count_util = positive_samples.groupby('DealID').size().reset_index(name='total_stage_count')
    sales_rep_deals_util = pd.merge(stage_freq[[sales_rep_id, 'DealID']], deal_stage_count_util, on='DealID', how='inner')
    avg_total_stages_util = sales_rep_deals_util.groupby(sales_rep_id)['total_stage_count'].mean().reset_index(name='avg_total_stages_util')

    avg_stage_freq_util = pd.merge(avg_stage_freq_util, avg_total_stages_util, on=sales_rep_id, how='inner')
    avg_stage_freq_util[stage_frequency_ratio] = avg_stage_freq_util[avg_stage_frequency] / avg_stage_freq_util['avg_total_stages_util']

    sales_rep_data = pd.merge(sales_rep_data, avg_stage_freq_util[[sales_rep_id, avg_stage_frequency, stage_frequency_ratio]],
                            on=sales_rep_id, how='inner')

    sales_rep_data = pd.merge(sales_rep_data, sales_rep_averages[[sales_rep_id, avg_headcount_bin, avg_revenue_bin]],
                            on=sales_rep_id, how='inner')

    activity_logs = activity_logs.merge(sales_rep_data, on=sales_rep_id, how='inner').drop_duplicates()
    activity_logs = activity_logs.merge(account_data, on='AccountID', how='inner')

    activity_logs['interaction'] = activity_logs.groupby(['AccountID', stage, sales_rep_id])['feedback'].transform('mean')
    activity_logs = activity_logs.drop(columns=['DealID', 'AccountID', 'feedback']).drop_duplicates()

    user_categorical_columns = [source, stage]
    user_numerical_columns = [headcount, annual_revenue]
    item_categorical_columns = [department, sales_rep_id, avg_headcount_bin, avg_revenue_bin]
    item_numerical_columns = [years_of_experience, avg_stage_frequency, stage_frequency_ratio,]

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
    utility = Utility()

    trained_model = model.train_model(train_dataset, learning_rate=0.0008, epochs=27)

    item_data = sales_rep_data
    sales_rep_features = item_data[item_categorical_columns + item_numerical_columns]
    item_data_categorical = sales_rep_features[item_categorical_columns]
    item_data_numerical = sales_rep_features[item_numerical_columns]

    item_data_categorical_ohe = item_preprocessor.ohe.transform(item_data_categorical)
    item_data_numerical_scaled = item_preprocessor.scaler.transform(item_data_numerical)
    item_data_preprocessed = np.hstack([item_data_numerical_scaled, item_data_categorical_ohe])
    item_data_tensor = tf.convert_to_tensor(item_data_preprocessed, dtype=tf.float32)
    item_embeddings = trained_model.item_embedding(item_data_tensor)

    user_count_dict = utility.get_item_user_counts(original_data, days_limit=days_limit)

    new_user = {
        source: 'Web Form',
        stage: 'Qualification',
        headcount: 170,
        annual_revenue: 10700000
    }

    top_3_items = model.recommend_items_for_new_user (
    new_user, 
    user_preprocessor.ohe, 
    user_preprocessor.scaler, 
    item_embeddings,
    item_data,  
    user_count_dict
    )
    print(top_3_items)

    item_embeddings = utility.automate_feedback_and_update_gradients(
        new_user,               
        top_3_items,       
        model,                  
        user_preprocessor.ohe, 
        user_preprocessor.scaler, 
        item_data,          
        item_preprocessor.ohe,
        item_preprocessor.scaler,
        item_data_tensor
    )

    top_3_items = model.recommend_items_for_new_user (
    new_user, 
    user_preprocessor.ohe, 
    user_preprocessor.scaler, 
    item_embeddings,
    item_data,  
    user_count_dict
    )
    print(top_3_items)