from flask import Flask, render_template, request
import pickle
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

movies = pickle.load(open('movies.pkl', 'rb'))
tfidf_matrix = pickle.load(open('tfidf.pkl', 'rb'))
indices = pickle.load(open('indices.pkl', 'rb'))

def recommend(movie_name):

    if movie_name not in indices:
        return []

    idx = indices[movie_name]

    movie_vector = tfidf_matrix[idx]

    similarities = cosine_similarity(
        movie_vector,
        tfidf_matrix
    )

    sim_scores = list(
        enumerate(similarities[0])
    )

    sim_scores = sorted(
        sim_scores,
        key=lambda x: x[1],
        reverse=True
    )

    sim_scores = sim_scores[1:11]

    movie_indices = [
        i[0]
        for i in sim_scores
    ]

    return movies['title'].iloc[
        movie_indices
    ].tolist()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/recommend", methods=["POST"])
def get_recommendations():

    movie = request.form["movie"]

    recommendations = recommend(movie)

    return render_template(
        "index.html",
        recommendations=recommendations,
        movie_name=movie
    )

if __name__ == "__main__":
    app.run(debug=True)