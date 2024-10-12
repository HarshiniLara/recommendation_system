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
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=0.0008)  

        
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
        # tf.print("Input shape", inputs[2][:5])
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
ohe_sales_reps = joblib.load('ohe_sales_reps.pkl')
scaler_sales_reps = joblib.load('scaler_sales_reps.pkl')
sales_rep_embeddings = np.load('sales_rep_embeddings.npy')
sales_rep = pd.read_csv('sales_rep.csv')
merged_dataset = pd.read_csv('merged_dataset.csv')
original_data = pd.read_csv('Activity_logs.csv')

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

def filter_latest_unique_days(df, timestamp_col='Timestamp', days_limit=7):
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


def get_sales_rep_lead_counts(df, timestamp_col='Timestamp', days_limit=7):
    df_filtered = filter_latest_unique_days(df, timestamp_col, days_limit)
    unique_leads = df_filtered[['AccountID', 'SalesRepID']].drop_duplicates()

    lead_count_per_rep = unique_leads.groupby('SalesRepID').size().reset_index(name='LeadCount')
    lead_count_dict = lead_count_per_rep.set_index('SalesRepID')['LeadCount'].to_dict()

    return lead_count_dict

lead_count_dict = get_sales_rep_lead_counts(original_data, days_limit=7)

def recommend_sales_reps_for_new_lead(new_lead, model, ohe_leads, scaler_leads, sales_rep_embeddings, sales_rep_details, lead_count_dict, threshold=3, top_k=3):
    new_lead_df = pd.DataFrame([new_lead])
    new_lead_categorical = ohe_leads.transform(new_lead_df[['Source', 'Stage']])
    new_lead_numerical = scaler_leads.transform(new_lead_df[['Headcount', 'AnnualRevenue']])
    new_lead_combined = np.hstack([new_lead_numerical, new_lead_categorical])
    new_lead_combined_tensor = tf.convert_to_tensor(new_lead_combined, dtype=tf.float32)
    new_lead_embedding = model.lead_embedding(new_lead_combined_tensor)
    new_lead_embedding_normalized = tf.nn.l2_normalize(new_lead_embedding, axis=1)
    sales_rep_embeddings_normalized = tf.nn.l2_normalize(sales_rep_embeddings, axis=1)
    cosine_similarities = tf.linalg.matmul(new_lead_embedding_normalized, sales_rep_embeddings_normalized, transpose_b=True)
    sorted_indices = tf.argsort(cosine_similarities, direction='DESCENDING').numpy().flatten()

    top_recommendations = []
    general_recommendations = []
    top_positions_filled = 0

    for idx in sorted_indices:
        sales_rep_id = sales_rep_details.iloc[idx]['SalesRepID']
        current_lead_count = lead_count_dict.get(sales_rep_id, 0)
        sales_rep_data = {
            'SalesRepID': sales_rep_id,
            'Department': sales_rep_details.iloc[idx]['Department'],
            'Cosine_Similarity_Score': cosine_similarities.numpy().flatten()[idx],
            'LeadCount': current_lead_count
        }
        
        if top_positions_filled < top_k:
            if current_lead_count <= threshold:
                top_recommendations.append(sales_rep_data)
                top_positions_filled += 1
            else:
                continue
        else:
            general_recommendations.append(sales_rep_data)

        if len(top_recommendations) + len(general_recommendations) >= top_k:
            break

    final_recommendations = top_recommendations + general_recommendations[:top_k - len(top_recommendations)]

    return pd.DataFrame(final_recommendations)

def collect_user_feedback(recommended_sales_reps):
    st.subheader("Provide Feedback for Recommended Sales Reps (Optional)")
    
    # Initialize feedback_options in session state if it doesn't exist
    if 'feedback_options' not in st.session_state:
        st.session_state.feedback_options = {}

    # Assuming top 3 sales reps are recommended
    if len(recommended_sales_reps) >= 3:
        for i in range(3):
            row = recommended_sales_reps.iloc[i]
            st.write(f"SalesRepID: {row['SalesRepID']}, Department: {row['Department']}, LeadCount: {row['LeadCount']}")
            
            key = f"feedback_{row['SalesRepID']}"
            
            # Use the existing selection if available, otherwise default to None
            current_selection = st.session_state.feedback_options.get(i, None)
            index = 0 if current_selection == 'Yes' else 1 if current_selection == 'No' else 2
            
            feedback = st.radio(
                f"Is SalesRepID {row['SalesRepID']} a good recommendation?",
                options=['Yes', 'No', 'Skip'],
                key=key,
                index=index
            )
            
            # Update the feedback_options in session_state
            if feedback != 'Skip':
                st.session_state.feedback_options[i] = feedback
            elif i in st.session_state.feedback_options:
                del st.session_state.feedback_options[i]

    return st.session_state.feedback_options


# Add this function to handle applying feedback
def apply_feedback(feedback_options):
    feedback_dict = {}
    for i, feedback in feedback_options.items():
        if feedback != 'Skip':
            feedback_dict[i] = 1 if feedback == 'Yes' else 0
    return feedback_dict

def automate_feedback_and_update_gradients(new_lead, user_feedback, recommended_sales_reps, model, ohe_leads, scaler_leads, sales_rep_data, ohe_sales_reps, scaler_sales_reps):
    new_lead_df = pd.DataFrame([new_lead])
    new_lead_categorical = ohe_leads.transform(new_lead_df[['Source', 'Stage']])
    new_lead_numerical = scaler_leads.transform(new_lead_df[['Headcount', 'AnnualRevenue']])
    new_lead_combined = np.hstack([new_lead_numerical, new_lead_categorical])
    new_lead_combined_tensor = tf.convert_to_tensor(new_lead_combined, dtype=tf.float32)

    for rep_idx, feedback in user_feedback.items():
        if feedback is not None: 
            sales_rep_id = recommended_sales_reps.iloc[rep_idx]['SalesRepID']
            sales_rep_row = sales_rep_data[sales_rep_data['SalesRepID'] == sales_rep_id]

            sales_rep_categorical = ohe_sales_reps.transform(sales_rep_row[['Department', 'SalesRepID', 'avg_headcount_bin', 'avg_revenue_bin']])
            sales_rep_numerical = scaler_sales_reps.transform(sales_rep_row[['YearsOfExperience', 'avg_stage_frequency', 'stage_frequency_ratio']])

            sales_rep_combined = np.hstack([sales_rep_numerical, sales_rep_categorical])
            sales_rep_combined_tensor = tf.convert_to_tensor(sales_rep_combined, dtype=tf.float32)

            with tf.GradientTape() as tape:
                cosine_similarity = model((new_lead_combined_tensor, sales_rep_combined_tensor))

                mse_loss = tf.keras.losses.MeanSquaredError()
                loss = mse_loss(tf.convert_to_tensor([[feedback]], dtype=tf.float32), cosine_similarity)

            gradients = tape.gradient(loss, model.trainable_variables)
            model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))

            st.write(f"Updated model for SalesRepID {sales_rep_id} with feedback: {feedback}")
def display_recommendations(new_lead, model, ohe_leads, scaler_leads, sales_rep_embeddings, sales_rep, lead_count_dict):
    top_3_sales_reps = recommend_sales_reps_for_new_lead(
        new_lead, 
        model, 
        ohe_leads, 
        scaler_leads, 
        sales_rep_embeddings,
        sales_rep,  
        lead_count_dict,  
        threshold=3,  
        top_k=3  
    )
    print("Recommended SalesRepIDs:", top_3_sales_reps['SalesRepID'].unique())

    st.header('Top 3 Recommended Sales Reps')
    st.write(top_3_sales_reps)
    return top_3_sales_reps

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
if 'top_3_sales_reps' not in st.session_state:
    st.session_state.top_3_sales_reps = None
if 'feedback_collected' not in st.session_state:
    st.session_state.feedback_collected = False
if st.button('Recommend Sales Reps'):
    st.session_state.top_3_sales_reps = display_recommendations(
        new_lead, 
        model, 
        ohe_leads, 
        scaler_leads, 
        sales_rep_embeddings,
        sales_rep,  
        lead_count_dict
    )
    

if st.session_state.top_3_sales_reps is not None:
    if st.button('Provide Feedback'):
        st.subheader("Feedback Section")
        st.session_state.feedback_collected = True
    if st.session_state.feedback_collected:
        user_feedback = collect_user_feedback(st.session_state.top_3_sales_reps)
        if st.button('Apply Feedback'):
            feedback_dict = apply_feedback(user_feedback)
            print("feedback", apply_feedback(user_feedback))

            automate_feedback_and_update_gradients(
                new_lead,               
                feedback_dict,    
                st.session_state.top_3_sales_reps,   
                model,                  
                ohe_leads, 
                scaler_leads,
                sales_rep,          
                ohe_sales_reps,
                scaler_sales_reps
            )
            sales_rep_features_ohe = ohe_sales_reps.transform(sales_rep[['Department', 'SalesRepID', 'avg_headcount_bin', 'avg_revenue_bin']])
            numerical_sales_rep_features = scaler_sales_reps.transform(sales_rep[['YearsOfExperience', 'avg_stage_frequency', 'stage_frequency_ratio']])
            sales_rep_features_combined = np.hstack([numerical_sales_rep_features, sales_rep_features_ohe])
            print("sales_rep_embeddings", sales_rep_embeddings[0])
            sales_rep_embeddings_updated = model.sales_rep_embedding(sales_rep_features_combined)
            print("sales_rep_embeddings_updated", sales_rep_embeddings_updated[0])
            st.subheader("Updated Recommendations")
            st.session_state.top_3_sales_reps = display_recommendations(
                new_lead, 
                model, 
                ohe_leads, 
                scaler_leads, 
                sales_rep_embeddings_updated,
                sales_rep,  
                lead_count_dict
            )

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

image1_path = "b_feedback.png"
image2_path = "a_feedback.png"

col1, col2 = st.columns(2)

with col1:
    st.image(image1_path, caption="Before feedback", use_column_width=True)
with col2:
    st.image(image2_path, caption="After feedback", use_column_width=True)
