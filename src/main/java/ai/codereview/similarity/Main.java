package ai.codereview.similarity;

import ai.codereview.embedding.CodeEmbeddingService;

public class Main {

    public static void main(String[] args) throws Exception {

        CodeEmbeddingService service = new CodeEmbeddingService();

        float[] emb1 = service.embed("public void hello() { System.out.println(\"Hi\"); }");
        float[] emb2 = service.embed("void sayhi(){ System.out.print(\"Bye\"); }");

        double sim = CosineSimilarity.compute(emb1, emb2);

        System.out.println("Embedding size = " + emb1.length);
        System.out.println("Cosine similarity = " + sim);
    }
}