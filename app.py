import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns

# Download NLTK data
@st.cache_resource
def download_nltk_data():
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)

download_nltk_data()

# Page configuration
st.set_page_config(
    page_title="YouTube Comment Sentiment Analysis",
    page_icon="🎵",
    layout="wide"
)

# Initialize components
stemmer = PorterStemmer()
analyzer = SentimentIntensityAnalyzer()

# Stopwords list
list_stopwords = stopwords.words('english')
list_stopwords.extend(['im', 'ive', 'id', 'ill', 'youre', 'hes', 'shes',
                       'its', 'thats', 'isnt', 'arent', 'wasnt', 'werent',
                       'dont', 'doesnt', 'didnt', 'cant', 'couldnt',
                       'amp', 'rt', 'u', 'ur', 'r', 'n', 'imma', 'gonna', 'wanna'])

# Indonesian sentiment lexicon
indonesian_negative = [
    'jelek', 'buruk', 'benci', 'bosan', 'busuk', 'bodoh', 'goblok', 'tolol',
    'sampah', 'payah', 'menyebalkan', 'kesal', 'marah', 'kecewa', 'sedih',
    'gagal', 'hancur', 'rusak', 'parah', 'najis', 'menjijikkan', 'ampas',
    'tai', 'bangsat', 'anjing', 'bajingan', 'sial', 'kampret', 'brengsek',
    'tidak bagus', 'tidak suka', 'sangat buruk', 'sangat jelek', 'membosankan'
]

indonesian_positive = [
    'bagus', 'keren', 'mantap', 'hebat', 'luar biasa', 'cantik', 'indah',
    'sempurna', 'terbaik', 'suka', 'cinta', 'senang', 'bahagia', 'gembira',
    'amazing', 'wow', 'asik', 'asyik', 'seru', 'menarik', 'top', 'jos',
    'sangat bagus', 'sangat keren', 'paling bagus', 'favorit'
]

# Preprocessing function
def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in list_stopwords]
    tokens = [stemmer.stem(word) for word in tokens]
    text = " ".join(tokens)
    return text

# Sentiment labeling function - uses ORIGINAL text for better accuracy
def get_sentiment_label(original_text):
    if not isinstance(original_text, str):
        return 'netral'
    
    text_lower = original_text.lower()
    
    # Check Indonesian words first
    indo_neg_count = sum(1 for word in indonesian_negative if word in text_lower)
    indo_pos_count = sum(1 for word in indonesian_positive if word in text_lower)
    
    # If Indonesian sentiment detected, use it
    if indo_neg_count > indo_pos_count:
        return 'negatif'
    elif indo_pos_count > indo_neg_count:
        return 'positif'
    
    # Use VADER on ORIGINAL text (not cleaned) for English sentiment
    score = analyzer.polarity_scores(original_text)
    compound = score['compound']
    
    if compound >= 0.05:
        return 'positif'
    elif compound <= -0.05:
        return 'negatif'
    else:
        return 'netral'

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("dataset_youtube_comments.csv")
    df = df[['Text']]
    df['Clean_Text'] = df['Text'].apply(preprocess_text)
    df['Sentiment'] = df['Text'].apply(get_sentiment_label)  # Use original text
    return df

# Main app
def main():
    st.title("🎵 YouTube Comment Sentiment Analysis")
    st.markdown("**Analisis Sentimen Comment Video Music**")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["📊 Dashboard", "🔍 Analyze Text", "📁 View Dataset"])
    
    # Load data
    try:
        df = load_data()
    except FileNotFoundError:
        st.error("Dataset file not found. Please ensure 'dataset_youtube_comments.csv' is in the same directory.")
        return
    
    if page == "📊 Dashboard":
        show_dashboard(df)
    elif page == "🔍 Analyze Text":
        analyze_text_page()
    elif page == "📁 View Dataset":
        view_dataset(df)

def show_dashboard(df):
    st.header("📊 Sentiment Analysis Dashboard")
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    total_comments = len(df)
    positive_count = len(df[df['Sentiment'] == 'positif'])
    neutral_count = len(df[df['Sentiment'] == 'netral'])
    negative_count = len(df[df['Sentiment'] == 'negatif'])
    
    col1.metric("Total Comments", f"{total_comments:,}")
    col2.metric("Positive", f"{positive_count:,}", f"{positive_count/total_comments*100:.1f}%")
    col3.metric("Neutral", f"{neutral_count:,}", f"{neutral_count/total_comments*100:.1f}%")
    col4.metric("Negative", f"{negative_count:,}", f"{negative_count/total_comments*100:.1f}%")
    
    st.markdown("---")
    
    # Charts
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.subheader("Sentiment Distribution")
        fig1, ax1 = plt.subplots(figsize=(8, 6))
        colors = ['#4CAF50', '#2196F3', '#F44336']
        sentiment_counts = df['Sentiment'].value_counts()
        ax1.pie(sentiment_counts.values, labels=sentiment_counts.index, 
                autopct='%1.1f%%', colors=colors, startangle=90,
                explode=(0.05, 0.05, 0.05))
        ax1.set_title('Sentiment Distribution')
        st.pyplot(fig1)
    
    with col_chart2:
        st.subheader("Sentiment Count")
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        sns.countplot(x='Sentiment', data=df, palette={'positif': '#4CAF50', 'netral': '#2196F3', 'negatif': '#F44336'}, ax=ax2)
        ax2.set_title('Sentiment Count Distribution')
        ax2.set_xlabel('Sentiment')
        ax2.set_ylabel('Count')
        st.pyplot(fig2)
    
    # Sample comments by sentiment
    st.markdown("---")
    st.subheader("Sample Comments by Sentiment")
    
    tab1, tab2, tab3 = st.tabs(["✅ Positive", "⚪ Neutral", "❌ Negative"])
    
    with tab1:
        positive_samples = df[df['Sentiment'] == 'positif']['Text'].head(5)
        for i, comment in enumerate(positive_samples, 1):
            st.write(f"{i}. {comment}")
    
    with tab2:
        neutral_samples = df[df['Sentiment'] == 'netral']['Text'].head(5)
        for i, comment in enumerate(neutral_samples, 1):
            st.write(f"{i}. {comment}")
    
    with tab3:
        negative_samples = df[df['Sentiment'] == 'negatif']['Text'].head(5)
        for i, comment in enumerate(negative_samples, 1):
            st.write(f"{i}. {comment}")

def analyze_text_page():
    st.header("🔍 Analyze Custom Text")
    st.markdown("Enter any text to analyze its sentiment (supports English & Indonesian).")
    
    user_text = st.text_area("Enter your text here:", height=150, 
                             placeholder="Type or paste text to analyze...")
    
    if st.button("Analyze Sentiment", type="primary"):
        if user_text.strip():
            # Process the text
            clean_text = preprocess_text(user_text)
            sentiment = get_sentiment_label(user_text)  # Use ORIGINAL text
            score = analyzer.polarity_scores(user_text)  # VADER on original text
            
            # Check Indonesian detection
            text_lower = user_text.lower()
            indo_neg = sum(1 for w in indonesian_negative if w in text_lower)
            indo_pos = sum(1 for w in indonesian_positive if w in text_lower)
            
            # Display results
            st.markdown("---")
            st.subheader("Analysis Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Original Text:**")
                st.write(user_text)
                st.markdown("**Cleaned Text:**")
                st.write(clean_text if clean_text else "(empty after cleaning)")
            
            with col2:
                # Sentiment result with color
                if sentiment == 'positif':
                    st.success(f"**Sentiment: {sentiment.upper()}** ✅")
                elif sentiment == 'negatif':
                    st.error(f"**Sentiment: {sentiment.upper()}** ❌")
                else:
                    st.info(f"**Sentiment: {sentiment.upper()}** ⚪")
                
                # Detection method
                if indo_neg > 0 or indo_pos > 0:
                    st.caption(f"Indonesian words detected: +{indo_pos} positive, -{indo_neg} negative")
                
                # Scores
                st.markdown("**VADER Sentiment Scores (English):**")
                st.write(f"- Positive: {score['pos']:.3f}")
                st.write(f"- Neutral: {score['neu']:.3f}")
                st.write(f"- Negative: {score['neg']:.3f}")
                st.write(f"- Compound: {score['compound']:.3f}")
            
            # Visualization of scores
            st.markdown("---")
            st.subheader("Score Visualization")
            
            # Create two visualizations
            col_viz1, col_viz2 = st.columns(2)
            
            with col_viz1:
                # Compound Score Gauge (this determines the sentiment!)
                fig1, ax1 = plt.subplots(figsize=(8, 3))
                compound = score['compound']
                
                # Color based on compound value
                if compound >= 0.05:
                    bar_color = '#4CAF50'  # Green - Positive
                elif compound <= -0.05:
                    bar_color = '#F44336'  # Red - Negative
                else:
                    bar_color = '#2196F3'  # Blue - Neutral
                
                # Draw compound score bar
                ax1.barh(['Compound\n(Decision)'], [compound], color=bar_color, height=0.5)
                ax1.set_xlim(-1, 1)
                ax1.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
                ax1.axvline(x=0.05, color='green', linestyle=':', alpha=0.3)
                ax1.axvline(x=-0.05, color='red', linestyle=':', alpha=0.3)
                ax1.set_xlabel('Score (-1 = Negative, +1 = Positive)')
                ax1.set_title('Compound Score (Determines Sentiment)', fontweight='bold')
                ax1.text(compound, 0, f' {compound:.3f}', va='center', fontweight='bold')
                
                st.pyplot(fig1)
                st.caption("⬆️ This compound score determines the final sentiment")
            
            with col_viz2:
                # Raw word proportion breakdown (informational only)
                fig2, ax2 = plt.subplots(figsize=(8, 3))
                categories = ['Positive', 'Neutral', 'Negative']
                values = [score['pos'], score['neu'], score['neg']]
                colors = ['#4CAF50', '#2196F3', '#F44336']
                
                bars = ax2.barh(categories, values, color=colors)
                ax2.set_xlim(0, 1)
                ax2.set_xlabel('Proportion')
                ax2.set_title('Word-Level Breakdown (Informational)', fontweight='bold')
                
                for bar, val in zip(bars, values):
                    ax2.text(val + 0.02, bar.get_y() + bar.get_height()/2, 
                           f'{val:.3f}', va='center')
                
                st.pyplot(fig2)
                st.caption("ℹ️ Raw word proportions - does NOT determine sentiment")
        else:
            st.warning("Please enter some text to analyze.")

def view_dataset(df):
    st.header("📁 Dataset Viewer")
    
    # Filters
    st.sidebar.subheader("Filters")
    sentiment_filter = st.sidebar.multiselect(
        "Filter by Sentiment",
        options=['positif', 'netral', 'negatif'],
        default=['positif', 'netral', 'negatif']
    )
    
    # Apply filter
    filtered_df = df[df['Sentiment'].isin(sentiment_filter)]
    
    # Display stats
    st.write(f"Showing {len(filtered_df):,} of {len(df):,} comments")
    
    # Search
    search_term = st.text_input("Search comments:", placeholder="Enter keyword...")
    if search_term:
        filtered_df = filtered_df[filtered_df['Text'].str.contains(search_term, case=False, na=False)]
        st.write(f"Found {len(filtered_df):,} matching comments")
    
    # Display dataframe
    st.dataframe(
        filtered_df[['Text', 'Sentiment']].reset_index(drop=True),
        use_container_width=True,
        height=500
    )
    
    # Download option
    csv = filtered_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Filtered Data as CSV",
        data=csv,
        file_name="filtered_sentiment_data.csv",
        mime="text/csv"
    )

if __name__ == "__main__":
    main()
