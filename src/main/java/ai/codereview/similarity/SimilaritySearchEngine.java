package ai.codereview.similarity;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

public class SimilaritySearchEngine {

    private final List<CodeEmbedding> index;

    public SimilaritySearchEngine(List<CodeEmbedding> index) {
        this.index = Objects.requireNonNull(index, "index");
    }

    /**
     * Ritorna i Top-K risultati ordinati per similarità decrescente.
     */
    public List<SearchResult> search(float[] queryVector, int topK) {
        return search(queryVector, topK, 0.0);
    }

    /**
     * Ritorna i Top-K risultati con una soglia minima di similarità.
     */
    public List<SearchResult> search(float[] queryVector, int topK, double minSimilarity) {

        Objects.requireNonNull(queryVector, "queryVector");

        List<SearchResult> results = new ArrayList<>();

        for (CodeEmbedding embedding : index) {
            double similarity = CosineSimilarity.compute(
                    queryVector,
                    embedding.getVector()
            );

            if (similarity >= minSimilarity) {
                results.add(new SearchResult(embedding, similarity));
            }
        }

        results.sort(null); // usa Comparable (decrescente)

        if (results.size() > topK) {
            return results.subList(0, topK);
        }

        return results;
    }

    /**
     * Shortcut semantico: solo match "forti"
     */
    public List<SearchResult> strongMatches(float[] queryVector, int topK) {
        return search(queryVector, topK, 0.85);
    }

    /**
     * Shortcut semantico: match medi
     */
    public List<SearchResult> mediumMatches(float[] queryVector, int topK) {
        return search(queryVector, topK, 0.70);
    }

    /**
     * Shortcut semantico: match deboli ma utili
     */
    public List<SearchResult> weakMatches(float[] queryVector, int topK) {
        return search(queryVector, topK, 0.55);
    }
}
