
from src.svd_recommender import SVDMovieRecommender

recommender = SVDMovieRecommender()

user_id = 1

print("\nPredicted rating:")
print(
    recommender.predict_rating(
        user_id,
        50
    )
)

print("\nTop 10 SVD recommendations:")

recommendations = recommender.recommend_movies(
    user_id,
    n=10
)

print(recommendations.to_string(index=False))
