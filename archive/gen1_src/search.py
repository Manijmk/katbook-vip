import pickle

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Loading stored embeddings...")

with open("data/embeddings/segments.pkl", "rb") as f:
    segments = pickle.load(f)

with open("data/embeddings/embeddings.pkl", "rb") as f:
    embeddings = pickle.load(f)

print(f"Loaded {len(segments)} transcript segments.")


while True:

    query = input("\nAsk a question (type 'exit' to quit): ")

    if query.lower() == "exit":
        break

    query_embedding = model.encode([query])

    similarities = cosine_similarity(query_embedding, embeddings)[0]

    ranked = similarities.argsort()[::-1]

    print("\nTop Results\n")

    for i in ranked[:5]:

        result = segments[i]

        print("=" * 70)
        print(f"Video      : {result['video']}.mp4")
        print(f"Timestamp  : {result['start']:.1f}s")
        print(f"Confidence : {similarities[i]:.3f}")
        print(f"Transcript : {result['text']}")