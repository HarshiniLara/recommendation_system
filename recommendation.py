from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
import tensorflow_recommenders as tfrs
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import MeanSquaredError

class Preprocessor:
    def __init__(self, categorical_columns, numerical_columns):
        self.categorical_columns = categorical_columns
        self.numerical_columns = numerical_columns
        self.ohe = OneHotEncoder(sparse_output=False, drop='first')
        self.scaler = MinMaxScaler()
    def fit_transform(self, train_data):
        # Handle categorical data
        categorical_data = train_data[self.categorical_columns]

        categorical_ohe = self.ohe.fit_transform(categorical_data)
        
        # Handle numerical data
        numerical_data = train_data[self.numerical_columns]
        numerical_scaled = self.scaler.fit_transform(numerical_data)
        
        # Combine both
        combined_features = np.hstack([numerical_scaled, categorical_ohe])
        return combined_features

    def transform(self, test_data):
        # Handle categorical data
        categorical_data = test_data[self.categorical_columns]
        categorical_ohe = self.ohe.transform(categorical_data)
        
        # Handle numerical data
        numerical_data = test_data[self.numerical_columns]
        numerical_scaled = self.scaler.transform(numerical_data)
        
        # Combine both
        combined_features = np.hstack([numerical_scaled, categorical_ohe])
        return combined_features

class TwoTowerRecommendationModel(tfrs.models.Model):
    def __init__(self, user_input_shape, item_input_shape, embedding_size=64, dropout_rate=0.2):
        super().__init__()
        
        # Embedding for users
        self.user_embedding = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(user_input_shape,)),
            tf.keras.layers.Dense(embedding_size, activation='relu'),
            tf.keras.layers.Dropout(dropout_rate),
        ])
        
        # Embedding for items
        self.item_embedding = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(item_input_shape,)),
            tf.keras.layers.Dense(embedding_size, activation='relu'),
            tf.keras.layers.Dropout(dropout_rate),
        ])

        self.recommendation_layer = tf.keras.layers.Dot(axes=1)

    def call(self, inputs):
        users, items = inputs
        user_embedding = self.user_embedding(users)
        item_embedding = self.item_embedding(items)
        return self.recommendation_layer([user_embedding, item_embedding])

    def compute_loss(self, inputs, training=False):
        users, items, interactions = inputs

        user_embeddings = self.user_embedding(users)
        item_embeddings = self.item_embedding(items)

        # Normalize embeddings
        user_embeddings_normalized = tf.nn.l2_normalize(user_embeddings, axis=1)
        item_embeddings_normalized = tf.nn.l2_normalize(item_embeddings, axis=1)

        # Compute cosine similarity
        cosine_similarity = tf.keras.layers.Dot(axes=1)([user_embeddings_normalized, item_embeddings_normalized])
        # cosine_similarity_normalized = (cosine_similarity + 1) / 2

        mse_loss = MeanSquaredError()
        loss = mse_loss(interactions, cosine_similarity)
        return loss

    def train_model(self, train_dataset, learning_rate=0.001, epochs=10):
        self.compile(optimizer=Adam(learning_rate=learning_rate), loss=self.compute_loss)
        self.fit(train_dataset, epochs=epochs)
        return self.user_embedding, self.item_embedding

    def recommend_items_for_new_user(self, new_user, ohe_user, scaler_user, item_embeddings, item_details):
        new_user_categorical = ohe_user.transform([[new_user[col] for col in ohe_user.feature_names_in_]])
        new_user_numerical = scaler_user.transform([[new_user[col] for col in scaler_user.feature_names_in_]])
        
        new_user_combined = np.hstack([new_user_numerical, new_user_categorical])
        
        new_user_combined_tensor = tf.convert_to_tensor(new_user_combined, dtype=tf.float32)
        new_user_embedding = self.user_embedding(new_user_combined_tensor)
        
        new_user_embedding_normalized = tf.nn.l2_normalize(new_user_embedding, axis=1)
        item_embeddings_normalized = tf.nn.l2_normalize(item_embeddings, axis=1)
        
        cosine_similarities = tf.tensordot(new_user_embedding_normalized, item_embeddings_normalized, axes=[[1], [1]])
        
        # cosine_similarities_normalized = (cosine_similarities + 1) / 2
        
        top_n_indices = tf.argsort(cosine_similarities, direction='DESCENDING')[:3].numpy().flatten()
        
        top_n_items = item_details.iloc[top_n_indices]
        
        return top_n_items

if __name__ == '__main__':
    data = pd.read_csv('merged_dataset.csv') 

    # columns_to_drop = ['unnecessary_column_1', 'unnecessary_column_2']  # Add actual column names
    # data.drop(columns=columns_to_drop, inplace=True)

    # data.fillna(data.mean(), inplace=True)

    data['interaction'] = data.groupby(['AccountID', 'Stage', 'SalesRepID'])['feedback'].transform('mean')

    interaction_data = data[['AccountID', 'Stage', 'SalesRepID', 'interaction']].drop_duplicates()

    data = data.merge(interaction_data, on=['AccountID', 'Stage', 'SalesRepID'], how='left')
    data['interaction'] = data['interaction_y']  
    data.drop(columns=['interaction_x', 'interaction_y'], inplace=True) 

    data = data.drop(columns=['feedback'])  

    data.drop_duplicates(inplace=True)

    user_categorical_columns = ['Source', 'Stage']
    user_numerical_columns = ['Headcount', 'AnnualRevenue']
    item_categorical_columns = ['Department', 'SalesRepID', 'avg_headcount_bin', 'avg_revenue_bin']
    item_numerical_columns = ['YearsOfExperience', 'avg_stage_frequency', 'stage_frequency_ratio']

    interaction_data = data[user_categorical_columns + user_numerical_columns + item_categorical_columns + item_numerical_columns + ['interaction']]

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
        user_input_shape=train_user_features.shape[1],
        item_input_shape=train_item_features.shape[1],
    )

    user_embedding_model, item_embedding_model = model.train_model(train_dataset, learning_rate=0.001, epochs=10)

    

    item_data = pd.read_csv("sales_rep.csv")

    sales_rep_features = item_data[item_categorical_columns + item_numerical_columns]

    item_data_categorical = sales_rep_features[item_categorical_columns]
    item_data_numerical = sales_rep_features[item_numerical_columns]

    item_data_categorical_ohe = item_preprocessor.ohe.transform(item_data_categorical)
    item_data_numerical_scaled = item_preprocessor.scaler.transform(item_data_numerical)

    item_data_preprocessed = np.hstack([item_data_numerical_scaled, item_data_categorical_ohe])

    item_data_tensor = tf.convert_to_tensor(item_data_preprocessed, dtype=tf.float32)
    item_embeddings = item_embedding_model(item_data_tensor)

    print("item_embeddings shape", item_embeddings.shape)
    new_user = {
        'Source': 'Web Form',
        'Stage': 'Value Proposition',
        'Headcount': 900,
        'AnnualRevenue': 45000000
    }

    top_3_items = model.recommend_items_for_new_user(
        new_user=new_user,
        ohe_user=user_preprocessor.ohe,
        scaler_user=user_preprocessor.scaler,
        item_embeddings=item_embeddings,
        item_details=item_data
    )

    print("Recommended items:")
    print(top_3_items)

