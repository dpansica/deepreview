package ai.codereview.similarity;

import java.text.DecimalFormat;
import java.util.Objects;

public final class SearchResult implements Comparable<SearchResult> {

    private static final DecimalFormat SCORE_FMT = new DecimalFormat("#.####");

    private final CodeEmbedding embedding;
    private final double similarity; // cosine similarity [0..1]

    public SearchResult(CodeEmbedding embedding, double similarity) {
        this.embedding = Objects.requireNonNull(embedding, "embedding");
        this.similarity = similarity;
    }

    // =========================
    // Accessors
    // =========================

    public CodeEmbedding getEmbedding() {
        return embedding;
    }

    public double getSimilarity() {
        return similarity;
    }

    public String getComment() {
        return embedding.getComment();
    }

    public String getSourceId() {
        return embedding.getId();
    }

    // =========================
    // Semantic helpers
    // =========================

    public boolean isStrongMatch() {
        return similarity >= 0.85;
    }

    public boolean isMediumMatch() {
        return similarity >= 0.70;
    }

    public boolean isWeakMatch() {
        return similarity >= 0.55;
    }

    // =========================
    // Sorting
    // =========================

    @Override
    public int compareTo(SearchResult other) {
        return Double.compare(other.similarity, this.similarity);
    }

    // =========================
    // Debug / logging
    // =========================

    @Override
    public String toString() {
        return "SearchResult{similarity=%s,source='%s',comment='%s'}".format(
                SCORE_FMT.format(similarity),
                embedding.getId(),
                embedding.getComment()
        );
    }
}