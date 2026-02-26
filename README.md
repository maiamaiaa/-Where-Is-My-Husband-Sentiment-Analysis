# 🎵 YouTube Comment Sentiment Analysis

Sentiment analysis web application for YouTube music video comments, specifically analyzing comments from **RAYE - "Where's My Husband"** music video.

## 🌐 Live Demo

**[View Live App](https://wheremyhusband-sentiment.streamlit.app/)**

## 📋 Features

- **Dashboard**: Visual overview of sentiment distribution with pie charts and bar graphs
- **Analyze Text**: Real-time sentiment analysis for custom text input
- **View Dataset**: Browse and filter the collected YouTube comments
- **Bilingual Support**: Supports both English and Indonesian sentiment detection

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Sentiment Analysis**: VADER (Valence Aware Dictionary and sEntiment Reasoner)
- **Machine Learning**: Scikit-learn, TensorFlow/Keras
- **Data Processing**: Pandas, NumPy, NLTK
- **Visualization**: Matplotlib, Seaborn

## 📁 Project Structure

```
├── app.py                          # Streamlit web application
├── sentiment_analysis.ipynb        # Full ML/DL experiment notebook
├── dataset_youtube_comments.csv    # Collected YouTube comments
├── scrapping.py                    # YouTube comment scraper
├── requirements.txt                # Python dependencies
└── visualization/                  # Generated charts and graphs
```

## 🚀 Local Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/maiamaiaa/-Where-Is-My-Husband-Sentiment-Analysis.git
   cd -Where-Is-My-Husband-Sentiment-Analysis
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run app.py
   ```

4. **Open in browser**
   ```
   http://localhost:8501
   ```

## 📊 Models Used

| Model | Description |
|-------|-------------|
| **VADER** | Lexicon-based sentiment analysis for real-time inference |
| **Naive Bayes** | Baseline ML classifier with TF-IDF features |
| **SVM** | Support Vector Machine classifier |
| **Bi-LSTM** | Bidirectional LSTM deep learning model |

## 📈 Sample Results

The analysis processes YouTube comments and classifies them into:
- **Positif** - Positive sentiment
- **Netral** - Neutral sentiment  
- **Negatif** - Negative sentiment

## 🔧 Requirements

```
pandas
nltk
vaderSentiment
scikit-learn
tensorflow
numpy
matplotlib
seaborn
streamlit>=1.31.0
```

## 📝 License

This project is for educational purposes.

---

Made with ❤️ for Sentiment Analysis course
