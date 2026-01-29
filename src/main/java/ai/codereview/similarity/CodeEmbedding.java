package ai.codereview.similarity;

public class CodeEmbedding {

    private final String id;          // es: MR_ID:FILE:METHOD
    private final float[] vector;     // embedding CodeBERT
    private final String comment;     // commento reviewer storico

    public CodeEmbedding(String id, float[] vector, String comment) {
        this.id = id;
        this.vector = vector;
        this.comment = comment;
    }

    public String getId() {
        return id;
    }

    public float[] getVector() {
        return vector;
    }

    public String getComment() {
        return comment;
    }
}