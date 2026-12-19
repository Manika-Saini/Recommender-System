# Movie Recommendation System

Ever wondered what movie you should watch next?

This project is a movie recommendation system built using Python and the MovieLens 100K dataset. It recommends movies based on user preferences, movie genres, ratings, and similarities between users.

I built and experimented with five different recommendation approaches to understand how each one works and compare their performance.

The main goal was to build a personalized recommendation system and find out which approach gives better recommendations.

🔗 **Live Application:** https://recommender-system-4.onrender.com

---

##  What does this project do?

The system recommends movies using five different approaches:

1. **Popularity-Based Filtering:** Recommends movies based on their ratings and popularity.
2. **Collaborative Filtering:** Finds users with similar movie preferences and recommends movies they enjoyed.
3. **Content-Based Filtering:** Recommends movies with genres similar to the movies a user likes.
4. **Hybrid Filtering:** Combines Collaborative and Content-Based Filtering for personalized recommendations.
5. **SVD (Matrix Factorization):** Learns hidden patterns between users and movies to predict ratings.

---

##  Tech Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Collaborative Filtering:** Cosine Similarity
- **Content-Based Filtering:** TF-IDF and Cosine Similarity
- **Matrix Factorization:** Surprise SVD
- **Web Application:** Streamlit
- **Development Tools:** VS Code, Jupyter Notebook
- **Version Control:** Git and GitHub

---

## 📁 Project Structure

```text
Recommender-System/
│
├── data/
│   └── ml-100k/
│
├── notebooks/
│   ├── evaluation.py
│   ├── svd_evaluation.py
│   ├── svd_tuning.py
│   ├── svd_ranking_evaluation.py
│   └── final_model_comparison.py
│
├── src/
│   ├── data_loader.py
│   ├── hybrid_recommender.py
│   └── svd_recommender.py
│
├── app/
│
├── requirements.txt
├── test_svd.py
├── weight_tuning_results.csv
├── evaluation_results.csv
├── final_model_comparison.csv
├── final_model_comparison_detailed.csv
└── README.md
```

---

##  How the Recommendation System Works

### 1. Popularity-Based Filtering

This is the baseline recommendation approach.

It identifies popular movies using their average ratings and number of ratings. It is also useful when there is little or no user interaction history.

### 2. Collaborative Filtering

This approach recommends movies by finding users who have similar tastes.

- Creates a user-movie rating matrix.
- Uses cosine similarity to find similar users.
- Uses ratings from similar users to recommend movies.

In simple words, if two users enjoy similar movies, movies liked by one user can be recommended to the other.

### 3. Content-Based Filtering

This approach focuses on movie characteristics rather than similarities between users.

- Extracts movie genres.
- Converts genre information into numerical features using TF-IDF.
- Uses cosine similarity to find movies with similar genre profiles.

For example, someone who enjoys action and thriller movies can receive recommendations with similar genres.

### 4. Hybrid Recommendation System

This is the primary recommendation approach in the project.

It combines Collaborative Filtering and Content-Based Filtering to use both user preferences and movie characteristics.

The final weights were selected through validation-based experiments.

**Hybrid Scoring Formula:**

```python
Hybrid Score = (0.70 * Collaborative Score) \
             + (0.30 * Content-Based Score)
```

The 70:30 combination achieved the highest NDCG@5 among the tested weight combinations on the validation data.

### 5. SVD-Based Recommendation

SVD stands for Singular Value Decomposition.

It is a matrix factorization technique that learns hidden patterns from user ratings and movie preferences.

The model predicts how much a user might like an unseen movie and recommends movies with the highest predicted ratings.

The SVD hyperparameters were also tuned using cross-validation.

---

## Model Evaluation

I evaluated all five recommendation approaches using the MovieLens 100K dataset.

### Evaluation Setup

| Parameter | Value |
|---|---|
| Dataset | MovieLens 100K |
| Training ratings | 80,000 |
| Testing ratings | 20,000 |
| Users evaluated | 100 |
| Recommendation cut-off | K = 5 |
| Relevant rating | Greater than or equal to 4 |
| Hybrid weights | 70% CF + 30% CB |

### Evaluation Metrics

- **Precision@5:** How many of the five recommended movies are relevant.
- **Recall@5:** How many relevant movies are successfully recommended.
- **NDCG@5:** Whether relevant movies appear near the top of the recommendation list.

### Final Model Comparison

| Model | Precision@5 | Recall@5 | NDCG@5 |
|---|---:|---:|---:|
| Collaborative | 0.3920 | 0.0842 | **0.4110** |
| Hybrid | **0.3940** | **0.0851** | 0.4103 |
| SVD | 0.1780 | 0.0270 | 0.1991 |
| Popularity | 0.1700 | 0.0261 | 0.1642 |
| Content-Based | 0.0660 | 0.0110 | 0.0732 |

### Performance Visualization

**Precision@5**

```text
Hybrid          ████████████████████  0.3940
Collaborative   ████████████████████  0.3920
SVD             █████████             0.1780
Popularity      █████████             0.1700
Content-Based   ███                   0.0660
```

**Recall@5**

```text
Hybrid          ████████████████████  0.0851
Collaborative   ████████████████████  0.0842
SVD             ██████                0.0270
Popularity      ██████                0.0261
Content-Based   ███                   0.0110
```

**NDCG@5**

```text
Collaborative   ████████████████████  0.4110
Hybrid          ████████████████████  0.4103
SVD             ██████████            0.1991
Popularity      ████████              0.1642
Content-Based   ████                  0.0732
```

### What did I learn from the results?

- Hybrid achieved the highest Precision@5 and Recall@5.
- Collaborative Filtering achieved the highest NDCG@5, although its difference from Hybrid was very small.
- SVD performed better than the Popularity-Based and Content-Based approaches in this experiment.
- Combining collaborative and content-based signals produced a strong overall recommendation approach.

Based on these results, Hybrid Filtering was selected as the primary recommendation approach.

---

##  Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Manika-Saini/Recommender-System.git

cd Recommender-System
```

### 2. Install the required libraries

```bash
pip install -r requirements.txt
```

### 3. Run the evaluation

To evaluate the Hybrid recommendation model:

```bash
python notebooks/evaluation.py
```

To evaluate SVD:

```bash
python notebooks/svd_evaluation.py
```

To compare all five recommendation approaches:

```bash
python notebooks/final_model_comparison.py
```

---

##  Dataset

This project uses the **MovieLens 100K Dataset** provided by GroupLens Research at the University of Minnesota.

Dataset: https://grouplens.org/datasets/movielens/100k/

It contains:

- 100,000 movie ratings.
- 943 users.
- 1,682 movies.
- Ratings on a scale of 1 to 5.

---

##  Future Improvements

- Improve recommendation diversity and personalization.
- Add explanations for why a particular movie was recommended.
- Experiment with more advanced recommendation algorithms.
- Evaluate performance on larger datasets and more users.
- Improve application performance and scalability.

---

##  Author

**Manika Saini**

B.Tech – Computer Science and Engineering (AI & ML)

GitHub: https://github.com/Manika-Saini

---

*Built with Python to explore recommendation algorithms, understand user preferences, and make movie discovery easier.*
