import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from scipy.sparse import csr_matrix
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('fivethirtyeight')
plt.rcParams['figure.figsize'] = (12, 6)
sns.set_palette("Set2")

# Load the dataset
def load_data():
    # Assuming the dataset is in the 'ml-100k' folder
    try:
        # Load ratings data
        ratings_cols = ['user_id', 'movie_id', 'rating', 'timestamp']
        ratings = pd.read_csv('ml-100k/u.data', sep='\t', names=ratings_cols, encoding='latin-1')
        
        # Load movie information
        movies_cols = ['movie_id', 'title', 'release_date', 'video_release_date', 'imdb_url', 
                      'unknown', 'action', 'adventure', 'animation', 'children', 'comedy', 
                      'crime', 'documentary', 'drama', 'fantasy', 'film_noir', 'horror', 
                      'musical', 'mystery', 'romance', 'sci_fi', 'thriller', 'war', 'western']
        movies = pd.read_csv('ml-100k/u.item', sep='|', names=movies_cols, encoding='latin-1')
        
        # Load user information
        users_cols = ['user_id', 'age', 'gender', 'occupation', 'zip_code']
        users = pd.read_csv('ml-100k/u.user', sep='|', names=users_cols, encoding='latin-1')
        
        print("Dataset loaded successfully!")
        return ratings, movies, users
    except FileNotFoundError as e:
        print(f"File not found: {e}")
        print("Please make sure the 'ml-100k' folder is in the current directory.")
        return None, None, None

# Exploratory Data Analysis
def explore_data(ratings, movies, users):
    print("=" * 60)
    print("RATINGS DATASET INFO:")
    print("=" * 60)
    print(ratings.info())
    print(f"\nNumber of ratings: {len(ratings)}")
    print(f"Number of users: {ratings['user_id'].nunique()}")
    print(f"Number of movies: {ratings['movie_id'].nunique()}")
    
    print("\n" + "=" * 60)
    print("RATINGS DISTRIBUTION:")
    print("=" * 60)
    print(ratings['rating'].value_counts().sort_index())
    
    # Plot rating distribution
    plt.figure(figsize=(10, 6))
    sns.countplot(x='rating', data=ratings)
    plt.title('Distribution of Ratings')
    plt.show()
    
    # Average rating per movie
    movie_stats = ratings.groupby('movie_id')['rating'].agg(['count', 'mean']).round(2)
    movie_stats = movie_stats.merge(movies[['movie_id', 'title']], on='movie_id')
    
    print("\nTop 10 most rated movies:")
    print(movie_stats.sort_values('count', ascending=False).head(10))
    
    print("\nTop 10 highest rated movies (with at least 50 ratings):")
    print(movie_stats[movie_stats['count'] >= 50].sort_values('mean', ascending=False).head(10))
    
    # User rating statistics
    user_stats = ratings.groupby('user_id')['rating'].agg(['count', 'mean']).round(2)
    print(f"\nAverage number of ratings per user: {user_stats['count'].mean():.2f}")
    print(f"Minimum number of ratings by a user: {user_stats['count'].min()}")
    print(f"Maximum number of ratings by a user: {user_stats['count'].max()}")
    
    # Plot distribution of number of ratings per user
    plt.figure(figsize=(10, 6))
    user_stats['count'].hist(bins=50)
    plt.title('Distribution of Number of Ratings per User')
    plt.xlabel('Number of Ratings')
    plt.ylabel('Count')
    plt.show()
    
    # User demographics
    print("\n" + "=" * 60)
    print("USER DEMOGRAPHICS:")
    print("=" * 60)
    print(users.describe())
    
    # Age distribution
    plt.figure(figsize=(10, 6))
    users['age'].hist(bins=30)
    plt.title('Age Distribution of Users')
    plt.xlabel('Age')
    plt.ylabel('Count')
    plt.show()
    
    # Gender distribution
    plt.figure(figsize=(6, 6))
    users['gender'].value_counts().plot.pie(autopct='%1.1f%%')
    plt.title('Gender Distribution')
    plt.ylabel('')
    plt.show()
    
    # Occupation distribution
    plt.figure(figsize=(12, 6))
    users['occupation'].value_counts().plot.bar()
    plt.title('Occupation Distribution')
    plt.xticks(rotation=45)
    plt.show()

# Create user-item matrix
def create_user_item_matrix(ratings):
    # Create a pivot table with users as rows and movies as columns
    user_item = ratings.pivot_table(index='user_id', columns='movie_id', values='rating')
    
    # Fill missing values with 0 (no rating)
    user_item = user_item.fillna(0)
    
    return user_item

# User-based collaborative filtering
def user_based_cf(user_item, user_id, movies, n_recommendations=10, n_similar_users=10):
    # Calculate user similarity
    user_similarity = cosine_similarity(user_item)
    user_similarity_df = pd.DataFrame(user_similarity, index=user_item.index, columns=user_item.index)
    
    # Get similar users
    similar_users = user_similarity_df[user_id].sort_values(ascending=False).iloc[1:n_similar_users+1]  # Exclude the user itself
    
    # Get movies rated by similar users but not by the target user
    target_user_ratings = user_item.loc[user_id]
    target_user_unrated = target_user_ratings[target_user_ratings == 0].index
    
    # Calculate predicted ratings for unrated movies
    predicted_ratings = []
    for movie_id in target_user_unrated:
        # Get ratings for this movie from similar users
        similar_users_ratings = user_item.loc[similar_users.index, movie_id]
        
        # Calculate weighted average based on similarity
        valid_ratings = similar_users_ratings > 0
        if valid_ratings.any():
            weighted_sum = np.dot(similar_users_ratings[valid_ratings], similar_users.values[valid_ratings])
            similarity_sum = np.sum(similar_users.values[valid_ratings])
            
            if similarity_sum > 0:
                predicted_rating = weighted_sum / similarity_sum
                predicted_ratings.append((movie_id, predicted_rating))
    
    # Sort by predicted rating and get top recommendations
    predicted_ratings.sort(key=lambda x: x[1], reverse=True)
    top_recommendations = predicted_ratings[:n_recommendations]
    
    # Get movie titles
    recommendations_with_titles = []
    for movie_id, rating in top_recommendations:
        movie_title = movies[movies['movie_id'] == movie_id]['title'].values[0]
        recommendations_with_titles.append((movie_title, rating))
    
    return recommendations_with_titles

# Item-based collaborative filtering
def item_based_cf(user_item, user_id, movies, n_recommendations=10):
    # Calculate item similarity
    item_similarity = cosine_similarity(user_item.T)
    item_similarity_df = pd.DataFrame(item_similarity, index=user_item.columns, columns=user_item.columns)
    
    # Get movies rated by the user
    user_ratings = user_item.loc[user_id]
    user_rated = user_ratings[user_ratings > 0].index
    
    # Calculate predicted ratings for unrated movies
    predicted_ratings = []
    for movie_id in user_item.columns:
        if user_ratings[movie_id] == 0:  # Unrated movie
            # Get similarity scores for this movie with movies rated by the user
            similarities = item_similarity_df.loc[movie_id, user_rated]
            
            # Get user's ratings for similar movies
            ratings = user_ratings[user_rated]
            
            # Calculate weighted average
            weighted_sum = np.dot(similarities, ratings)
            similarity_sum = np.sum(similarities)
            
            if similarity_sum > 0:
                predicted_rating = weighted_sum / similarity_sum
                predicted_ratings.append((movie_id, predicted_rating))
    
    # Sort by predicted rating and get top recommendations
    predicted_ratings.sort(key=lambda x: x[1], reverse=True)
    top_recommendations = predicted_ratings[:n_recommendations]
    
    # Get movie titles
    recommendations_with_titles = []
    for movie_id, rating in top_recommendations:
        movie_title = movies[movies['movie_id'] == movie_id]['title'].values[0]
        recommendations_with_titles.append((movie_title, rating))
    
    return recommendations_with_titles

# Matrix Factorization with SVD
def matrix_factorization(ratings, user_id, movies, n_recommendations=10, n_factors=50):
    # Create user-item matrix
    user_item = ratings.pivot_table(index='user_id', columns='movie_id', values='rating').fillna(0)
    
    # Convert to sparse matrix
    user_item_sparse = csr_matrix(user_item.values)
    
    # Apply SVD
    svd = TruncatedSVD(n_components=n_factors, random_state=42)
    user_factors = svd.fit_transform(user_item_sparse)
    item_factors = svd.components_.T
    
    # Reconstruct the matrix
    reconstructed_matrix = np.dot(user_factors, item_factors.T)
    
    # Convert back to DataFrame
    reconstructed_df = pd.DataFrame(reconstructed_matrix, index=user_item.index, columns=user_item.columns)
    
    # Get predictions for the user
    user_predictions = reconstructed_df.loc[user_id]
    
    # Get movies not rated by the user
    user_ratings = user_item.loc[user_id]
    unrated_movies = user_ratings[user_ratings == 0].index
    
    # Get top recommendations
    recommendations = []
    for movie_id in unrated_movies:
        predicted_rating = user_predictions[movie_id]
        recommendations.append((movie_id, predicted_rating))
    
    # Sort by predicted rating
    recommendations.sort(key=lambda x: x[1], reverse=True)
    top_recommendations = recommendations[:n_recommendations]
    
    # Get movie titles
    recommendations_with_titles = []
    for movie_id, rating in top_recommendations:
        movie_title = movies[movies['movie_id'] == movie_id]['title'].values[0]
        recommendations_with_titles.append((movie_title, rating))
    
    return recommendations_with_titles

# Evaluate using precision at K
def precision_at_k(actual, predicted, k=10):
    # Get top K predicted items
    top_k_predicted = predicted[:k]
    
    # Calculate how many of them are in the actual set
    hits = len(set(top_k_predicted) & set(actual))
    
    return hits / k

# Evaluate recommendation systems
def evaluate_recommendations(ratings, movies, user_id, methods=['user_based', 'item_based', 'svd']):
    # Split ratings into train and test
    train, test = train_test_split(ratings, test_size=0.2, random_state=42)
    
    # Create user-item matrix from training data
    user_item_train = train.pivot_table(index='user_id', columns='movie_id', values='rating').fillna(0)
    
    # Get actual movies rated by the user in test set
    actual_ratings = test[test['user_id'] == user_id]
    actual_movies = actual_ratings[actual_ratings['rating'] >= 4]['movie_id'].tolist()  # Consider ratings >=4 as positive
    
    results = {}
    
    if 'user_based' in methods:
        # User-based collaborative filtering
        user_based_recs = user_based_cf(user_item_train, user_id, movies, n_recommendations=20)
        user_based_movies = [movies[movies['title'] == title]['movie_id'].values[0] for title, _ in user_based_recs]
        precision_user = precision_at_k(actual_movies, user_based_movies)
        results['user_based'] = precision_user
    
    if 'item_based' in methods:
        # Item-based collaborative filtering
        item_based_recs = item_based_cf(user_item_train, user_id, movies, n_recommendations=20)
        item_based_movies = [movies[movies['title'] == title]['movie_id'].values[0] for title, _ in item_based_recs]
        precision_item = precision_at_k(actual_movies, item_based_movies)
        results['item_based'] = precision_item
    
    if 'svd' in methods:
        # Matrix factorization with SVD
        svd_recs = matrix_factorization(train, user_id, movies, n_recommendations=20)
        svd_movies = [movies[movies['title'] == title]['movie_id'].values[0] for title, _ in svd_recs]
        precision_svd = precision_at_k(actual_movies, svd_movies)
        results['svd'] = precision_svd
    
    return results

# Get user's rated movies
def get_user_ratings(ratings, movies, user_id):
    user_ratings = ratings[ratings['user_id'] == user_id]
    user_ratings = user_ratings.merge(movies[['movie_id', 'title']], on='movie_id')
    return user_ratings[['title', 'rating']].sort_values('rating', ascending=False)

# Main function
def main():
    print("MOVIE RECOMMENDATION SYSTEM")
    print("=" * 50)
    
    # Load data
    ratings, movies, users = load_data()
    if ratings is None:
        return
    
    # Explore data
    explore_data(ratings, movies, users)
    
    # Create user-item matrix
    user_item = create_user_item_matrix(ratings)
    
    # Select a user for demonstration (user with ID 1)
    user_id = 1
    print(f"\nGenerating recommendations for user {user_id}...")
    
    # Show user's current ratings
    print("\n" + "="*50)
    print(f"USER {user_id}'S CURRENT RATINGS:")
    print("="*50)
    user_ratings = get_user_ratings(ratings, movies, user_id)
    print(user_ratings.head(10))
    
    # User-based collaborative filtering
    print("\n" + "="*50)
    print("USER-BASED COLLABORATIVE FILTERING RECOMMENDATIONS")
    print("="*50)
    user_based_recs = user_based_cf(user_item, user_id, movies)
    for i, (title, rating) in enumerate(user_based_recs, 1):
        print(f"{i}. {title} (predicted rating: {rating:.2f})")
    
    # Item-based collaborative filtering
    print("\n" + "="*50)
    print("ITEM-BASED COLLABORATIVE FILTERING RECOMMENDATIONS")
    print("="*50)
    item_based_recs = item_based_cf(user_item, user_id, movies)
    for i, (title, rating) in enumerate(item_based_recs, 1):
        print(f"{i}. {title} (predicted rating: {rating:.2f})")
    
    # Matrix factorization with SVD
    print("\n" + "="*50)
    print("MATRIX FACTORIZATION (SVD) RECOMMENDATIONS")
    print("="*50)
    svd_recs = matrix_factorization(ratings, user_id, movies)
    for i, (title, rating) in enumerate(svd_recs, 1):
        print(f"{i}. {title} (predicted rating: {rating:.2f})")
    
    # Evaluate the recommendation systems
    print("\n" + "="*50)
    print("EVALUATION (Precision at K)")
    print("="*50)
    evaluation_results = evaluate_recommendations(ratings, movies, user_id)
    
    for method, precision in evaluation_results.items():
        print(f"{method}: {precision:.4f}")
    
    # Compare the methods
    plt.figure(figsize=(10, 6))
    methods = list(evaluation_results.keys())
    precision_values = list(evaluation_results.values())
    plt.bar(methods, precision_values)
    plt.title('Precision at K for Different Recommendation Methods')
    plt.ylabel('Precision')
    plt.show()

if __name__ == "__main__":
    main()