
import sys
import html
import textwrap
from pathlib import Path

import streamlit as st


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.hybrid_recommender import recommender


st.set_page_config(
    page_title="CineVerse | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# HTML RENDERING
# ==================================================

def render_html(content):
    st.html(textwrap.dedent(content).strip())


# ==================================================
# CUSTOM CSS
# ==================================================

render_html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@500;600;700&display=swap');

:root {
    --background: #101014;
    --surface: #1B1B21;
    --surface-light: #24232A;
    --gold: #C5A46D;
    --gold-light: #D8BC8B;
    --pink: #D5A6B8;
    --text: #F5F2EC;
    --muted: #AAA7A5;
    --border: #302F35;
}

.stApp {
    background: var(--background);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

[data-testid="stSidebar"] {
    background: #17171C;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] h2 {
    font-family: 'Playfair Display', serif;
    color: var(--gold-light);
    letter-spacing: 2px;
}

[data-testid="stSidebar"] .stRadio label {
    color: #DDD8D0;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #AAA7A5;
}

/* GENERAL HEADINGS */

.section-heading {
    font-family: 'Playfair Display', serif;
    color: #E9E0D0;
    font-size: 27px;
    margin-top: 22px;
    margin-bottom: 5px;
}

.section-subtitle {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 20px;
}

/* INTRODUCTION */

.intro-strip {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    padding: 12px 0 22px 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 30px;
}

.intro-label {
    color: var(--gold);
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 3px;
    margin-bottom: 8px;
}

.intro-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(30px, 4vw, 43px);
    color: #F4EFE6;
    line-height: 1.2;
}

.intro-description {
    color: #AAA7A5;
    font-size: 13px;
    max-width: 380px;
    line-height: 1.8;
    text-align: right;
}

/* FEATURED FILM */

.featured-card {
    position: relative;
    overflow: hidden;
    display: grid;
    grid-template-columns: 1.1fr 0.9fr;
    min-height: 330px;
    border: 1px solid #48403D;
    border-radius: 17px;
    background:
        radial-gradient(circle at 85% 15%,
        rgba(213,166,184,0.13), transparent 28%),
        linear-gradient(120deg, #28252B, #19191F 75%);
    margin-bottom: 32px;
}

.featured-content {
    padding: 38px 38px;
    position: relative;
    z-index: 2;
}

.featured-tag {
    color: var(--gold-light);
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 3px;
    margin-bottom: 23px;
}

.featured-title {
    font-family: 'Playfair Display', serif;
    color: #F5F0E8;
    font-size: clamp(28px, 3.5vw, 43px);
    line-height: 1.2;
    margin-bottom: 15px;
}

.featured-description {
    color: #BDB8B7;
    font-size: 13px;
    line-height: 1.8;
    max-width: 500px;
}

.featured-rating {
    color: var(--gold-light);
    font-size: 13px;
    font-weight: 700;
    margin-top: 20px;
}

.featured-art {
    position: relative;
    min-height: 280px;
    overflow: hidden;
    background:
        radial-gradient(ellipse at 60% 45%,
        rgba(197,164,109,0.26), transparent 38%),
        radial-gradient(ellipse at 35% 75%,
        rgba(213,166,184,0.18), transparent 40%),
        linear-gradient(145deg, #38303A, #1C1B23);
}

.featured-art:before {
    content: "";
    position: absolute;
    width: 210px;
    height: 290px;
    border: 1px solid rgba(216,188,139,0.4);
    border-radius: 110px 110px 12px 12px;
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%) rotate(8deg);
    box-shadow:
        0 0 50px rgba(197,164,109,0.08),
        inset 0 0 50px rgba(197,164,109,0.05);
}

.featured-art:after {
    content: "CINEMA";
    position: absolute;
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
    color: rgba(216,188,139,0.65);
    font-family: 'Playfair Display', serif;
    font-size: 22px;
    letter-spacing: 8px;
}

/* MOVIE CARDS */

.movie-art {
    height: 190px;
    border-radius: 10px;
    border: 1px solid #39343A;
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(circle at 75% 20%,
        rgba(213,166,184,0.22), transparent 30%),
        linear-gradient(145deg, #39323D, #202029 70%);
    transition: 0.25s ease;
}

.movie-art:hover {
    border-color: var(--gold);
    transform: translateY(-4px);
}

.movie-art:before {
    content: "✦";
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    color: rgba(216,188,139,0.7);
    font-size: 37px;
}

.movie-art.art-1 {
    background:
        radial-gradient(circle at 25% 25%,
        rgba(197,164,109,0.26), transparent 34%),
        linear-gradient(145deg, #353039, #1A1B22);
}

.movie-art.art-2 {
    background:
        radial-gradient(circle at 75% 25%,
        rgba(213,166,184,0.24), transparent 34%),
        linear-gradient(145deg, #332C38, #1C1B24);
}

.movie-art.art-3 {
    background:
        radial-gradient(circle at 45% 80%,
        rgba(119,139,157,0.24), transparent 36%),
        linear-gradient(145deg, #292F3A, #191A22);
}

.movie-art.art-4 {
    background:
        radial-gradient(circle at 70% 70%,
        rgba(197,164,109,0.2), transparent 35%),
        linear-gradient(145deg, #39312D, #1B1A20);
}

.movie-title {
    color: var(--text);
    font-weight: 700;
    font-size: 13px;
    margin-top: 10px;
    min-height: 34px;
    line-height: 1.4;
}

.movie-meta {
    color: var(--muted);
    font-size: 11px;
    line-height: 1.5;
    margin-top: 3px;
}

.movie-rating {
    color: var(--gold-light);
    font-size: 12px;
    margin-top: 7px;
    font-weight: 700;
}

/* MOOD COLLECTIONS */

.mood-card {
    min-height: 125px;
    border-radius: 12px;
    border: 1px solid #38343B;
    padding: 19px;
    background: linear-gradient(135deg, #24232A, #19191F);
    transition: 0.25s ease;
    margin-bottom: 10px;
}

.mood-card:hover {
    border-color: var(--gold);
    transform: translateY(-3px);
}

.mood-number {
    color: var(--gold);
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 700;
}

.mood-name {
    color: #F2EDE4;
    font-family: 'Playfair Display', serif;
    font-size: 21px;
    margin-top: 12px;
}

.mood-description {
    color: #AAA7A5;
    font-size: 11px;
    margin-top: 5px;
    line-height: 1.5;
}

/* HIDDEN GEMS */

.gem-note {
    background:
        linear-gradient(110deg,
        rgba(197,164,109,0.09),
        rgba(213,166,184,0.04));
    border: 1px solid #413A3B;
    border-radius: 12px;
    padding: 18px 20px;
    color: #C7C0B8;
    font-size: 12px;
    line-height: 1.7;
    margin-bottom: 20px;
}

/* OTHER COMPONENTS */

.stButton > button {
    background: var(--gold);
    color: #17151A;
    border: 1px solid var(--gold);
    border-radius: 8px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: var(--gold-light);
    color: #17151A;
    border-color: var(--gold-light);
}

.stTextInput label,
.stSelectbox label,
.stSlider label,
.stNumberInput label {
    color: #DED8D0;
}

.stTextInput input,
.stNumberInput input {
    color: var(--text);
}

div[data-baseweb="input"],
div[data-baseweb="select"] {
    background: var(--surface);
}

div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 14px;
    border-radius: 10px;
}

hr {
    border-color: var(--border);
}

@media(max-width: 750px) {
    .featured-card {
        grid-template-columns: 1fr;
    }

    .featured-art {
        min-height: 190px;
    }

    .intro-strip {
        display: block;
    }

    .intro-description {
        text-align: left;
        margin-top: 12px;
    }
}

</style>
""")


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def is_missing(value):
    return value is None or str(value).lower() in (
        "nan", "none", ""
    )


def format_genres(genres):
    if is_missing(genres):
        return "Genre unavailable"

    return str(genres).replace("|", " • ")


def add_average_ratings(data):

    data = data.copy()

    rating_lookup = (
        recommender.popularity
        .set_index("movie_id")["mean"]
    )

    if "avg_rating" not in data.columns:
        data["avg_rating"] = data["movie_id"].map(
            rating_lookup
        )

    return data


def display_movies(data, columns=4):

    if data is None or data.empty:
        st.info("No movies found.")
        return

    for start in range(0, len(data), columns):

        batch = data.iloc[start:start + columns]
        movie_columns = st.columns(columns)

        for position, (col, (_, movie)) in enumerate(
            zip(movie_columns, batch.iterrows())
        ):

            title = str(movie.get("title", "Untitled"))
            genres = format_genres(movie.get("genres", ""))
            rating = movie.get("avg_rating")

            with col:

                art_style = (start + position) % 4

                render_html(f"""
                <div class="movie-art art-{art_style}"></div>
                """)

                render_html(f"""
                <div class="movie-title">
                    {html.escape(title)}
                </div>

                <div class="movie-meta">
                    {html.escape(genres)}
                </div>
                """)

                if not is_missing(rating):

                    try:
                        render_html(f"""
                        <div class="movie-rating">
                            ★ {float(rating):.1f}/5
                        </div>
                        """)
                    except (ValueError, TypeError):
                        pass

                reason = movie.get("reason")

                if not is_missing(reason):
                    st.caption(str(reason))


def get_genre_movies(genre, n=8):

    movies = recommender.movies.copy()

    matches = movies[
        movies["genres"].fillna("").str.contains(
            rf"(^|\|){genre}(\||$)",
            case=False,
            regex=True
        )
    ]

    matches = add_average_ratings(matches)

    matches = matches.sort_values(
        "avg_rating",
        ascending=False,
        na_position="last"
    )

    return matches.head(n)


def get_similar_movies(movie_id, n=10):

    index = recommender.movie_id_to_index.get(int(movie_id))

    if index is None:
        return recommender.popular_movies(n)

    similarities = recommender.content_similarity[index]
    similar_indices = similarities.argsort()[::-1]

    results = []

    for idx in similar_indices:

        candidate_id = int(recommender.movie_ids[idx])

        if candidate_id == int(movie_id):
            continue

        results.append(candidate_id)

        if len(results) == n:
            break

    movies = recommender.movies.set_index("movie_id")

    result = movies.reindex(results).reset_index()
    result = result.dropna(subset=["title"])

    return add_average_ratings(result)


def heading(title, subtitle=None):

    render_html(f"""
    <div class="section-heading">
        {html.escape(title)}
    </div>
    """)

    if subtitle:

        render_html(f"""
        <div class="section-subtitle">
            {html.escape(subtitle)}
        </div>
        """)


# ==================================================
# HIDDEN GEMS - UPDATED AND FIXED
# ==================================================

def get_hidden_gems(n=8):

    popularity = recommender.popularity.copy()

    # Make movie_id a column if it is currently the index.
    if "movie_id" not in popularity.columns:

        popularity = popularity.reset_index()

        if "movie_id" not in popularity.columns:

            popularity = popularity.rename(
                columns={
                    popularity.columns[0]: "movie_id"
                }
            )

    # Check whether rating count is available.
    if "count" not in popularity.columns:
        return get_genre_movies("Drama", n)

    # Select less frequently rated movies
    # with a reasonable amount of rating information.
    gems = popularity[
        (popularity["count"] >= 20)
        & (popularity["count"] <= 100)
    ].copy()

    if gems.empty:
        return get_genre_movies("Drama", n)

    # Sort by rating and rating count.
    gems = gems.sort_values(
        ["mean", "count"],
        ascending=[False, True]
    )

    # Prepare movie details.
    movie_details = recommender.movies.copy()

    # Keep only details that are missing from gems.
    required_columns = ["movie_id"]

    for column in ["title", "genres"]:

        if column not in gems.columns:
            required_columns.append(column)

    # Merge only when additional movie details are needed.
    if len(required_columns) > 1:

        movie_details = movie_details[
            required_columns
        ].drop_duplicates(subset=["movie_id"])

        gems = gems.merge(
            movie_details,
            on="movie_id",
            how="left"
        )

    # Handle possible duplicate column names.
    if "title" not in gems.columns:

        if "title_y" in gems.columns:
            gems["title"] = gems["title_y"]

        elif "title_x" in gems.columns:
            gems["title"] = gems["title_x"]

    if "genres" not in gems.columns:

        if "genres_y" in gems.columns:
            gems["genres"] = gems["genres_y"]

        elif "genres_x" in gems.columns:
            gems["genres"] = gems["genres_x"]

    # If movie titles are still unavailable, use fallback.
    if "title" not in gems.columns:
        return get_genre_movies("Drama", n)

    # Remove records without a movie title.
    gems = gems.dropna(subset=["title"])

    # Add average rating for display_movies().
    gems["avg_rating"] = gems["mean"]

    return gems.head(n).reset_index(drop=True)


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("## CINEVERSE")

    st.caption("THE ART OF FINDING YOUR NEXT FILM")

    st.divider()

    page = st.radio(
        "EXPLORE",
        [
            "Home",
            "Explore Movies",
            "For You",
            "Popular Movies",
            "Similar Movies"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### Your next movie awaits.")

    st.caption(
        "Discover timeless favourites, explore new genres "
        "and find something worth watching."
    )

    st.divider()

    st.caption("Powered by MovieLens 100K")


# ==================================================
# HOME PAGE
# ==================================================

if page == "Home":

    # INTRODUCTION

    render_html("""
    <div class="intro-strip">

        <div>
            <div class="intro-label">
                WELCOME TO CINEVERSE
            </div>

            <div class="intro-title">
                Stories worth staying in for.
            </div>
        </div>

        <div class="intro-description">
            A space for unforgettable stories, unexpected
            discoveries and your next favourite film.
        </div>

    </div>
    """)

    # FEATURED FILM

    popular = recommender.popular_movies(10)
    popular = add_average_ratings(popular)

    if not popular.empty:

        featured = popular.iloc[0]

        featured_title = html.escape(
            str(featured.get("title", "Featured Film"))
        )

        featured_genres = html.escape(
            format_genres(featured.get("genres", ""))
        )

        featured_rating = featured.get("avg_rating")

        rating_text = (
            f"★ {float(featured_rating):.1f}/5 audience rating"
            if not is_missing(featured_rating)
            else "A popular choice among viewers"
        )

        render_html(f"""
        <div class="featured-card">

            <div class="featured-content">

                <div class="featured-tag">
                    ✦ &nbsp; EDITOR'S SPOTLIGHT
                </div>

                <div class="featured-title">
                    {featured_title}
                </div>

                <div class="featured-description">
                    A standout pick from the CineVerse collection.
                    Explore its genres and discover why viewers
                    have made it a favourite.
                    <br><br>
                    {featured_genres}
                </div>

                <div class="featured-rating">
                    {html.escape(rating_text)}
                </div>

            </div>

            <div class="featured-art"></div>

        </div>
        """)

    # POPULAR PICKS

    heading(
        "Popular Picks",
        "A few favourites to make choosing your next film easier."
    )

    if not popular.empty:
        display_movies(popular.head(4), columns=4)

    st.write("")

    # MOOD COLLECTIONS

    heading(
        "What's your mood tonight?",
        "Choose the kind of story you're in the mood for."
    )

    mood_collections = [
        (
            "01",
            "Romance",
            "Love stories and emotional connections."
        ),
        (
            "02",
            "Comedy",
            "Light-hearted films and good laughs."
        ),
        (
            "03",
            "Action",
            "Adventure, energy and excitement."
        ),
        (
            "04",
            "Thriller",
            "Mystery, suspense and unexpected twists."
        ),
        (
            "05",
            "Drama",
            "Powerful stories and memorable characters."
        ),
        (
            "06",
            "Sci-Fi",
            "Different worlds and bigger possibilities."
        )
    ]

    mood_columns = st.columns(3)

    for index, (number, genre, description) in enumerate(
        mood_collections
    ):

        with mood_columns[index % 3]:

            render_html(f"""
            <div class="mood-card">

                <div class="mood-number">
                    COLLECTION / {number}
                </div>

                <div class="mood-name">
                    {html.escape(genre)}
                </div>

                <div class="mood-description">
                    {html.escape(description)}
                </div>

            </div>
            """)

    # EXPLORE MOOD COLLECTION

    mood_choice = st.selectbox(
        "Explore a mood collection",
        [
            "Romance",
            "Comedy",
            "Action",
            "Thriller",
            "Drama",
            "Sci-Fi"
        ],
        key="home_mood_choice"
    )

    mood_movies = get_genre_movies(mood_choice, 4)

    display_movies(mood_movies, columns=4)

    st.write("")

    # HIDDEN GEMS

    heading(
        "Hidden Gems",
        "Less frequently rated films that deserve a closer look."
    )

    render_html("""
    <div class="gem-note">
        ✧ &nbsp; Not every great film has thousands of ratings.
        This collection looks for well-rated titles with a
        smaller number of audience ratings.
    </div>
    """)

    hidden_gems = get_hidden_gems(8)

    display_movies(hidden_gems, columns=4)

    st.write("")

    # MADE FOR YOU

    st.divider()

    heading(
        "Made for You",
        "Let your viewing history help us find your next watch."
    )

    user_min = int(recommender.user_item.index.min())
    user_max = int(recommender.user_item.index.max())

    col1, col2 = st.columns([2, 1])

    with col1:

        home_user_id = st.number_input(
            "Enter your MovieLens User ID",
            min_value=user_min,
            max_value=user_max,
            value=user_min,
            step=1,
            key="home_user_id"
        )

    with col2:

        home_number = st.selectbox(
            "Number of suggestions",
            [5, 10, 15, 20],
            index=1,
            key="home_recommendation_count"
        )

    if st.button(
        "Discover movies for me",
        key="home_recommend_button",
        use_container_width=True
    ):

        with st.spinner("Finding movies you might enjoy..."):

            recommendations = recommender.recommend_movies(
                int(home_user_id),
                int(home_number)
            )

            st.session_state["home_recommendations"] = recommendations

            st.session_state["home_recommendation_user"] = int(
                home_user_id
            )

    if "home_recommendations" in st.session_state:

        if (
            st.session_state["home_recommendation_user"]
            != int(home_user_id)
        ):

            st.info(
                "Your user ID has changed. "
                "Click the button to refresh your recommendations."
            )

        else:

            heading(
                "Your recommendations",
                "Selected using your existing hybrid recommendation engine."
            )

            display_movies(
                st.session_state["home_recommendations"],
                columns=4
            )

    # FOOTER

    st.write("")
    st.divider()

    render_html("""
    <div style="
        text-align:center;
        padding:28px 10px;
    ">

        <div style="
            font-family:'Playfair Display',serif;
            color:#D8BC8B;
            font-size:24px;
            margin-bottom:9px;
        ">
            Every film has a story.
        </div>

        <div style="
            color:#AAA7A5;
            font-size:12px;
            letter-spacing:1px;
        ">
            FIND YOUR NEXT FAVOURITE WITH CINEVERSE
        </div>

    </div>
    """)


# ==================================================
# EXPLORE MOVIES
# ==================================================

elif page == "Explore Movies":

    heading(
        "Explore the collection",
        "Search for a favourite or find something completely new."
    )

    search = st.text_input(
        "Search by movie title",
        placeholder="Try Titanic, Toy Story, Star Wars..."
    )

    all_genres = sorted({
        genre
        for value in recommender.movies["genres"].fillna("")
        for genre in str(value).split("|")
        if genre and genre != "(no genres listed)"
    })

    genre = st.selectbox(
        "Filter by genre",
        ["All Genres"] + all_genres
    )

    movies = recommender.movies.copy()

    if search:

        movies = movies[
            movies["title"].str.contains(
                search,
                case=False,
                na=False
            )
        ]

    if genre != "All Genres":

        movies = movies[
            movies["genres"].fillna("").str.contains(
                rf"(^|\|){genre}(\||$)",
                case=False,
                regex=True
            )
        ]

    movies = add_average_ratings(movies)

    st.caption(f"{len(movies)} movies found")

    display_movies(movies.head(60), columns=5)


# ==================================================
# PERSONALIZED RECOMMENDATIONS
# ==================================================

elif page == "For You":

    heading(
        "Made for you",
        "A selection based on your movie rating history."
    )

    user_id = st.number_input(
        "MovieLens User ID",
        min_value=int(recommender.user_item.index.min()),
        max_value=int(recommender.user_item.index.max()),
        value=int(recommender.user_item.index.min()),
        step=1
    )

    number = st.slider(
        "Number of recommendations",
        5, 20, 10
    )

    if st.button(
        "Find my next movie",
        use_container_width=True
    ):

        with st.spinner("Finding your next watch..."):

            recommendations = recommender.recommend_movies(
                int(user_id),
                number
            )

            st.session_state["recommendations"] = recommendations
            st.session_state["recommendation_user"] = int(user_id)

    if "recommendations" in st.session_state:

        if st.session_state["recommendation_user"] != int(user_id):

            st.info(
                "Your user ID has changed. "
                "Click the button to refresh your recommendations."
            )

        else:

            recommendations = st.session_state["recommendations"]

            heading(
                "Your watchlist starts here",
                "Here are some films selected for you."
            )

            display_movies(recommendations, columns=4)


# ==================================================
# POPULAR MOVIES
# ==================================================

elif page == "Popular Movies":

    heading(
        "Popular movies",
        "Films that have earned their place among viewer favourites."
    )

    number = st.slider(
        "Number of movies",
        5, 30, 10
    )

    display_movies(
        recommender.popular_movies(number),
        columns=5
    )


# ==================================================
# SIMILAR MOVIES
# ==================================================

elif page == "Similar Movies":

    heading(
        "Find something similar",
        "Choose a movie you enjoyed and discover what to watch next."
    )

    movie_options = recommender.movies.sort_values("title")

    selected_movie = st.selectbox(
        "Select a movie",
        movie_options["movie_id"].tolist(),
        format_func=lambda x: recommender.title_by_id.get(
            x, str(x)
        )
    )

    number = st.slider(
        "Number of suggestions",
        5, 20, 10
    )

    if st.button(
        "Find similar movies",
        use_container_width=True
    ):

        similar = get_similar_movies(
            selected_movie,
            number
        )

        selected_title = recommender.title_by_id.get(
            selected_movie,
            str(selected_movie)
        )

        heading(
            f"Similar to {selected_title}",
            "You might enjoy these as well."
        )

        display_movies(similar, columns=5)
