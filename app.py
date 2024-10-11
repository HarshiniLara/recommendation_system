import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import tensorflow_recommenders as tfrs
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
import joblib

class SalesRepRecommendationModel(tfrs.models.Model):
    def __init__(self, lead_features, sales_rep_features):
        super().__init__()

        if isinstance(lead_features, list):
            lead_features = np.array(lead_features)
        if isinstance(sales_rep_features, list):
            sales_rep_features = np.array(sales_rep_features)

        self.lead_features = lead_features 
        self.sales_rep_features = sales_rep_features
        
        self.lead_embedding = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(lead_features.shape[1],)),
            tf.keras.layers.Dense(223, activation='relu'),
            tf.keras.layers.Dropout(0.4),  
        ])

        self.sales_rep_embedding = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(sales_rep_features.shape[1],)),
            tf.keras.layers.Dense(223, activation='relu'),
            tf.keras.layers.Dropout(0.4), 
        ])

    def call(self, inputs):
        leads, sales_reps = inputs
        lead_embedding = self.lead_embedding(leads)
        sales_rep_embedding = self.sales_rep_embedding(sales_reps)
        return tf.keras.layers.Dot(axes=1)([lead_embedding, sales_rep_embedding])
    
    def compute_loss(self, inputs, training=False):
        leads, sales_reps, interactions = inputs

        lead_embeddings = self.lead_embedding(leads)
        sales_rep_embeddings = self.sales_rep_embedding(sales_reps)

        lead_embeddings_normalized = tf.nn.l2_normalize(lead_embeddings, axis=1)
        sales_rep_embeddings_normalized = tf.nn.l2_normalize(sales_rep_embeddings, axis=1)

        cosine_similarity = tf.keras.layers.Dot(axes=1)([lead_embeddings_normalized, sales_rep_embeddings_normalized])

        mse_loss = tf.keras.losses.MeanSquaredError()
        loss = mse_loss(interactions, cosine_similarity)
        
        return loss
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'lead_features': self.lead_features,
            'sales_rep_features': self.sales_rep_features,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(
            lead_features=config['lead_features'],
            sales_rep_features=config['sales_rep_features']
        )
    

model = tf.keras.models.load_model('sales_rep_recommendation_model.h5', custom_objects={'SalesRepRecommendationModel': SalesRepRecommendationModel}, compile=False)

ohe_leads = joblib.load('ohe_leads.pkl')
scaler_leads = joblib.load('scaler_leads.pkl')
sales_rep_embeddings = np.load('sales_rep_embeddings.npy')
sales_rep = pd.read_csv('sales_rep.csv')
merged_dataset = pd.read_csv('merged_dataset.csv')

# Perform PCA for Sales Rep Embeddings Visualization
def plot_sales_rep_embeddings(sales_rep_embeddings, sales_rep_details):
    pca = PCA(n_components=2)
    sales_rep_embeddings_2d_pca = pca.fit_transform(sales_rep_embeddings)

    sales_rep_df_pca = pd.DataFrame(sales_rep_embeddings_2d_pca, columns=['x', 'y'])
    sales_rep_df_pca['SalesRepID'] = sales_rep_details['SalesRepID']

    plt.figure(figsize=(12, 8))
    sns.scatterplot(data=sales_rep_df_pca, x='x', y='y', hue='SalesRepID', palette='viridis', legend='full')
    plt.title('PCA Visualization of Sales Rep Embeddings')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid()
    st.pyplot(plt)

# Define recommendation function
def recommend_sales_reps_for_new_lead(new_lead, model, ohe_leads, scaler_leads, sales_rep_embeddings, sales_rep_details):
    new_lead_df = pd.DataFrame([new_lead])
    
    new_lead_categorical = ohe_leads.transform(new_lead_df[['Source', 'Stage']])
    new_lead_numerical = scaler_leads.transform(new_lead_df[['Headcount', 'AnnualRevenue']])
    
    new_lead_combined = np.hstack([new_lead_numerical, new_lead_categorical])
    
    new_lead_combined_tensor = tf.convert_to_tensor(new_lead_combined, dtype=tf.float32)
    new_lead_embedding = model.lead_embedding(new_lead_combined_tensor)
    new_lead_embedding_normalized = tf.nn.l2_normalize(new_lead_embedding, axis=1)
    
    sales_rep_embeddings_normalized = tf.nn.l2_normalize(sales_rep_embeddings, axis=1)
    
    cosine_similarities = tf.linalg.matmul(new_lead_embedding_normalized, sales_rep_embeddings_normalized, transpose_b=True)
    
    top_3_indices = tf.argsort(cosine_similarities, direction='DESCENDING')[:3].numpy().flatten()
    top_3_sales_reps = sales_rep_details.iloc[top_3_indices]

    recommendations_df = top_3_sales_reps.copy()
    recommendations_df['Cosine_Similarity_Score'] = cosine_similarities.numpy().flatten()[top_3_indices]

    return recommendations_df[:3]

st.title('Sales Rep Recommendation System')

st.header('Enter New Lead Information')

source = st.selectbox("Select Source:", ['Web Form', 'Trade Show', 'Referral'])
stage = st.selectbox("Select Stage:", ['Qualification', 'Value Proposition', 'Proposal/Price Quote ', 'Negotiation/Review'])
headcount = st.number_input("Headcount (10 - 1000):", min_value=10, max_value=1000)
annual_revenue = st.number_input("Annual Revenue (1,000,000 - 50,000,000):", min_value=1000000, max_value=50000000)

new_lead = {
    'Source': source,
    'Stage': stage,
    'Headcount': headcount,
    'AnnualRevenue': annual_revenue
}

if st.button('Recommend Sales Reps'):
    top_3_sales_reps = recommend_sales_reps_for_new_lead(
        new_lead,
        model,
        ohe_leads,
        scaler_leads,
        sales_rep_embeddings,
        sales_rep
    )
    
    st.header('Top 3 Recommended Sales Reps')
    st.write(top_3_sales_reps)

st.header("Metrics")
metrics_data = {
    'Metric': ['Precision', 'Recall', 'NDCG', 'F1 Score', 'Personalization', 'Coverage'],
    'Value': [0.7176, 0.5373, 0.5954, 0.7221, 0.7469, 1] 
}

metrics_df = pd.DataFrame(metrics_data)
st.table(metrics_df)

st.header("Scale and Memory Stats")

scale_memory_data = {
    'Train Time (s)': [0.92, 0.94, 0.98, 1.12, 1.37],
    'Pred Time (s)': [0.016, 0.016, 0.016, 0.016, 0.016],
    'Train Peak Memory (MB)': [505.7, 505.7, 507, 507.19, 507.02],
    'Pred Peak Memory (MB)': [506.27, 506.06, 506.15, 509.53, 511.05]
}

scale_index = ['100', '500', '1000', '3250', '6774']

scale_memory_df = pd.DataFrame(scale_memory_data, index=scale_index)

st.table(scale_memory_df)


st.header("Sales Rep Embedding Visualization (PCA)")
plot_sales_rep_embeddings(sales_rep_embeddings, sales_rep)

st.header("Frequency of the sales rep being recommendations for the test set")

image1_path = "sales_rep_data.png"
image2_path = "before.png"
image3_path = "after.png"

col1, col2, col3 = st.columns(3)

with col1:
    st.image(image1_path, caption="Sales Rep data", use_column_width=True)
with col2:
    st.image(image2_path, caption="frequency_before_optimizing", use_column_width=True)
with col3:
    st.image(image3_path, caption="frequency_after_optimizing", use_column_width=True)

def plot_sales_rep_assignment_count(merged_df, sales_rep_df):
    sales_rep_counts = merged_df['SalesRepID'].value_counts().reset_index()
    sales_rep_counts.columns = ['SalesRepID', 'Count']

    sales_rep_counts_ordered = sales_rep_df[['SalesRepID']].merge(sales_rep_counts, on='SalesRepID', how='left').fillna(0)

    plt.figure(figsize=(10, 6))
    sns.barplot(x='SalesRepID', y='Count', data=sales_rep_counts_ordered, palette='viridis', order=sales_rep_counts_ordered['SalesRepID'])

    plt.xlabel('Sales Rep ID')
    plt.ylabel('Number of Times Assigned in dataset')
    plt.title('Sales Rep Assignment Count')
    plt.xticks(rotation=90)
    plt.tight_layout()

    st.pyplot(plt)

plot_sales_rep_assignment_count(merged_dataset, sales_rep)

