package ai.codereview.similarity;

import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer;
import ai.onnxruntime.*;
import java.nio.file.Paths;
import java.util.Arrays;

public class CodeBERTWithTokenizer {

    public static void main(String[] args) throws Exception {

        // 1️⃣ Carica tokenizer
        HuggingFaceTokenizer tokenizer = HuggingFaceTokenizer.newInstance(
                Paths.get("src/main/resources/models/codebert-tokenizer")
        );

        // 2️⃣ Tokenizza il codice
        String code = "public static void main(String[] args) { System.out.println(\"Hello\"); }";
        ai.djl.huggingface.tokenizers.Encoding encoding = tokenizer.encode(code);

        // 3️⃣ Estrai input_ids e attention_mask
        long[] inputIds = encoding.getIds();          // long[]
        long[] attentionMask = encoding.getAttentionMask(); // long[]

        // 4️⃣ Padding a 128
        int maxLen = 128;
        inputIds = Arrays.copyOf(inputIds, maxLen);
        attentionMask = Arrays.copyOf(attentionMask, maxLen);

        // 5️⃣ Setup ONNX
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession session = env.createSession(
                Paths.get("src/main/resources/models/codebert.onnx").toString(),
                new OrtSession.SessionOptions()
        );

        // 6️⃣ Crea tensori
        OnnxTensor inputIdsTensor = OnnxTensor.createTensor(env, new long[][]{inputIds});
        OnnxTensor attentionMaskTensor = OnnxTensor.createTensor(env, new long[][]{attentionMask});

        // 7️⃣ Mappa input
        java.util.Map<String, OnnxTensor> inputs = java.util.Map.of(
                "input_ids", inputIdsTensor,
                "attention_mask", attentionMaskTensor
        );

        // 8️⃣ Inference
        OrtSession.Result result = session.run(inputs);

        float[][][] embeddings = (float[][][]) result.get(0).getValue();
        float[] clsEmbedding = embeddings[0][0];

        System.out.println("Embedding CLS dimension = " + clsEmbedding.length);
        System.out.println("Primi 10 valori: " + Arrays.toString(Arrays.copyOf(clsEmbedding, 10)));
    }
}
