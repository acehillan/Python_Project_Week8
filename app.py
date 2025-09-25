# app.py

# ==============================================================================
# Part 1, 2, 3: Data Loading, Cleaning, Analysis, and Visualization
# ==============================================================================

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from collections import Counter
import re
from nltk.corpus import stopwords
import nltk
from wordcloud import WordCloud

# Using a decorator to cache the data loading and cleaning process.
@st.cache_data
def load_and_prepare_data():
    """
    Loads the CORD-19 metadata.csv, cleans the data, and prepares it for analysis.
    Returns the cleaned DataFrame.
    """
    try:
        df = pd.read_csv('/Users/mac/Desktop/Python_Week8/metadata.csv', low_memory=False)
    except FileNotFoundError:
        st.error("Error: The file 'metadata.csv' was not found. Please check the file path.")
        st.stop()

    # --- Part 2: Data Cleaning and Preparation ---
    df_cleaned = df.copy()
    columns_to_drop = [
        'mag_id', 'arxiv_id', 'who_covidence_id',
        'pdf_json_files', 'pmc_json_files', 'url', 'doi',
        'pmcid', 'pubmed_id', 's2_id', 'sha'
    ]
    df_cleaned = df_cleaned.drop(columns=columns_to_drop, errors='ignore')

    df_cleaned['title'] = df_cleaned['title'].fillna('Unknown')
    df_cleaned['abstract'] = df_cleaned['abstract'].fillna('')
    df_cleaned['authors'] = df_cleaned['authors'].fillna('Unknown')
    df_cleaned['journal'] = df_cleaned['journal'].fillna('Unknown')

    df_cleaned = df_cleaned.dropna(subset=['publish_time'])
    df_cleaned['publish_time'] = pd.to_datetime(df_cleaned['publish_time'], errors='coerce')
    df_cleaned['year'] = df_cleaned['publish_time'].dt.year

    return df_cleaned

# Load the cleaned data using the cached function
df_cleaned = load_and_prepare_data()

# --- Part 4: Streamlit Application ---

st.title("CORD-19 Data Explorer")
st.write("A simple application to explore the CORD-19 research dataset.")

# Add interactive element: a year slider
min_year = int(df_cleaned['year'].min())
max_year = int(df_cleaned['year'].max())
year_range = st.slider(
    "Select Year Range",
    min_year,
    max_year,
    (2019, max_year)
)

# Filter the DataFrame based on the slider's value
filtered_df = df_cleaned[
    (df_cleaned['year'] >= year_range[0]) & (df_cleaned['year'] <= year_range[1])
]

# Display Visualizations
st.header("Publications by Year")
year_counts = filtered_df['year'].value_counts().sort_index()
fig_year, ax_year = plt.subplots(figsize=(10, 5))
ax_year.bar(year_counts.index, year_counts.values)
ax_year.set_xlabel("Year")
ax_year.set_ylabel("Number of Papers")
ax_year.set_title(f"Publications from {year_range[0]} to {year_range[1]}")
st.pyplot(fig_year)
st.markdown("---")

st.header("Top Publishing Journals")
top_journals = filtered_df['journal'].value_counts().head(10)
fig_journals, ax_journals = plt.subplots(figsize=(10, 5))
top_journals.sort_values().plot(kind='barh', ax=ax_journals)
ax_journals.set_xlabel("Number of Papers")
ax_journals.set_ylabel("Journal")
st.pyplot(fig_journals)
st.markdown("---")

# Download stopwords if you haven't already
try:
    stop_words = set(stopwords.words('english'))
except:
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))

st.header("Most Frequent Words in Titles")
all_titles = ' '.join(filtered_df['title'].str.lower().tolist())
words = re.findall(r'\b\w+\b', all_titles)
filtered_words = [word for word in words if word not in stop_words and len(word) > 2]
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(' '.join(filtered_words))
fig_wordcloud, ax_wordcloud = plt.subplots(figsize=(10, 5))
ax_wordcloud.imshow(wordcloud, interpolation='bilinear')
ax_wordcloud.axis('off')
ax_wordcloud.set_title('Most Frequent Words in Paper Titles')
st.pyplot(fig_wordcloud)
st.markdown("---")

# Show a sample of the data
st.header("Sample Data")
st.dataframe(filtered_df[['title', 'authors', 'journal', 'publish_time']].head(20))